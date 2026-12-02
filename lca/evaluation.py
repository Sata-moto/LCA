"""Evaluation utilities for MCQ and open-ended tasks."""

from __future__ import annotations

import re

from .client import LLMClient


def probe_mcq(client: LLMClient, item: dict, conditions: dict[str, str | None]) -> dict:
    out = {"id": item["id"], "answer": item["answer"]}
    for name, rationale in conditions.items():
        probs, pred = client.mcq_distribution(item["question"], rationale, item["options"])
        out[f"best_{name}"] = pred
        out[f"c_{name}"] = int(pred == item["answer"])
        out[f"p_{name}"] = float(probs.get(item["answer"], 0.0))
    return out


def normalize_answer(text: str) -> str:
    text = re.sub(r"\\boxed\{([^}]+)\}", r"\1", text)
    text = re.sub(r"\$+", "", text)
    text = re.sub(r"\\left|\\right|\\,|\\;|\\!", "", text)
    return re.sub(r"\s+", " ", text.lower().strip()).rstrip(".")


def _to_float(text: str) -> float | None:
    text = text.replace(",", "").replace(" ", "")
    frac = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", text)
    if frac:
        den = int(frac.group(2))
        return int(frac.group(1)) / den if den else None
    try:
        return float(text)
    except ValueError:
        return None


def _last_number(text: str) -> float | None:
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    for tok in reversed(re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)):
        value = _to_float(tok)
        if value is not None:
            return value
    return None


def deterministic_open_judge(gold: str, pred: str) -> int | None:
    gold_f = _to_float(normalize_answer(gold)) or _last_number(gold)
    pred_f = _last_number(pred)
    if gold_f is not None and pred_f is not None:
        tol = max(1e-6, abs(gold_f) * 1e-4)
        return int(abs(gold_f - pred_f) <= tol)
    gold_n = normalize_answer(gold)
    pred_n = normalize_answer(pred)
    if gold_n and pred_n and (gold_n == pred_n or gold_n in pred_n or pred_n in gold_n):
        return 1
    return None


def llm_open_judge(client: LLMClient, question: str, gold: str, pred: str) -> int:
    prompt = (
        "Problem: {question}\nCorrect answer: {gold}\nStudent answer: {pred}\n"
        "Is the student's answer mathematically equivalent to the correct answer? Reply YES or NO."
    ).format(question=question[:700], gold=gold[:200], pred=pred[:200])
    choice = client.chat(
        [
            {"role": "system", "content": "You are a strict math answer evaluator."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=5,
    )[0]
    return int((choice.message.content or "").strip().upper().startswith("YES"))


def probe_open(client: LLMClient, item: dict, conditions: dict[str, str | None], use_llm_judge: bool = True) -> dict:
    out = {"id": item["id"], "answer": item["answer"]}
    for name, rationale in conditions.items():
        pred = client.generate_short_answer(item["question"], rationale)
        correct = deterministic_open_judge(item["answer"], pred)
        if correct is None and use_llm_judge:
            correct = llm_open_judge(client, item["question"], item["answer"], pred)
        out[f"pred_{name}"] = pred
        out[f"c_{name}"] = int(correct or 0)
    return out
