"""OpenAI-compatible model client.

The paper experiments used an OpenAI-compatible chat-completions interface
with ``enable_thinking=False`` when supported by the serving backend.
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass


ASK_MCQ = "What is the answer? Reply with only the letter."


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    disable_thinking: bool = True
    external_api: bool = False
    max_retries: int = 5


class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config
        self._tls = threading.local()

    def client(self) -> OpenAI:
        if not hasattr(self._tls, "client"):
            from openai import OpenAI

            self._tls.client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
            )
        return self._tls.client

    def chat(self, messages: list[dict], **kwargs):
        request = {
            "model": self.config.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 1,
        }
        request.update(kwargs)
        if self.config.disable_thinking and not self.config.external_api:
            request.setdefault(
                "extra_body",
                {"chat_template_kwargs": {"enable_thinking": False}},
            )
        for attempt in range(self.config.max_retries):
            try:
                return self.client().chat.completions.create(**request).choices
            except Exception:
                if attempt + 1 == self.config.max_retries:
                    raise
                time.sleep(min(2**attempt, 20))
        raise RuntimeError("unreachable")

    def generate_cot(self, question: str, max_tokens: int = 4096) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful assistant that solves problems step by step."},
            {"role": "user", "content": question + "\n\nLet's solve this step by step."},
        ]
        choice = self.chat(messages, max_tokens=max_tokens)[0]
        msg = choice.message
        reasoning = getattr(msg, "reasoning_content", None)
        return (reasoning or msg.content or "").strip()

    def mcq_distribution(self, question: str, rationale: str | None, options: list[str]) -> tuple[dict[str, float], str]:
        if rationale is None:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question + "\n" + ASK_MCQ},
            ]
        else:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question},
                {"role": "assistant", "content": rationale},
                {"role": "user", "content": ASK_MCQ},
            ]
        choices = self.chat(
            messages,
            max_tokens=1,
            logprobs=True,
            top_logprobs=20,
        )
        raw = {option: -30.0 for option in options}
        lp = choices[0].logprobs
        if lp and lp.content:
            for tok in lp.content[0].top_logprobs:
                text = tok.token.strip()
                if text in raw:
                    raw[text] = max(raw[text], tok.logprob)
        probs = {key: math.exp(value) for key, value in raw.items()}
        total = sum(probs.values()) or 1.0
        norm = {key: value / total for key, value in probs.items()}
        return norm, max(norm, key=norm.get)

    def direct_cot_answer(self, question: str, options: list[str], max_tokens: int = 4096) -> tuple[str | None, str]:
        messages = [
            {"role": "system", "content": "You are a helpful assistant that solves problems step by step."},
            {
                "role": "user",
                "content": question
                + '\n\nLet\'s solve this step by step. End your response with "Final answer: X", where X is the option letter.',
            },
        ]
        choice = self.chat(messages, max_tokens=max_tokens)[0]
        text = (getattr(choice.message, "content", None) or getattr(choice.message, "reasoning_content", None) or "").strip()
        return parse_option(text, options), text

    def generate_short_answer(self, question: str, rationale: str | None, max_tokens: int = 64) -> str:
        if rationale is None:
            messages = [
                {"role": "system", "content": "You are a concise math problem solver."},
                {"role": "user", "content": question + "\n\nGive only the final number or expression."},
            ]
        else:
            messages = [
                {"role": "system", "content": "You are a concise math problem solver."},
                {"role": "user", "content": question},
                {"role": "assistant", "content": rationale},
                {"role": "user", "content": "Based on the reasoning above, give only the final number or expression."},
            ]
        return (self.chat(messages, max_tokens=max_tokens)[0].message.content or "").strip()


def parse_option(text: str, options: list[str]) -> str | None:
    valid = {option.upper() for option in options}
    if not text:
        return None
    patterns = [
        r"(?:final\s+answer|answer)\s*(?:is|:)?\s*[\(\[]?([A-Z])[\)\].]?",
        r"(?:correct\s+(?:answer|option|choice))\s*(?:is|:)?\s*[\(\[]?([A-Z])",
        r"\\boxed\{\s*([A-Z])\s*\}",
    ]
    upper = text.upper()
    for pattern in patterns:
        matches = re.findall(pattern, upper, flags=re.I)
        for match in reversed(matches):
            if match in valid:
                return match
    tail = upper[-400:]
    for match in reversed(re.findall(r"(?<![A-Z0-9])[\(\[]?([A-Z])[\)\].]?(?![A-Z0-9])", tail)):
        if match in valid:
            return match
    return None
