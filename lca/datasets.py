"""Dataset adapters used by the main LCA experiments.

All loaders return dictionaries with a shared schema:

MCQ items:
  id, question, answer, options, choices, raw_question, subject, is_open=False

Open-ended items:
  id, question, answer, raw_question, answer_raw, is_open=True
"""

from __future__ import annotations

import random
import re
from typing import Callable

from datasets import load_dataset


DatasetLoader = Callable[[], list[dict]]
REGISTRY: dict[str, DatasetLoader] = {}


def register(name: str) -> Callable[[DatasetLoader], DatasetLoader]:
    def wrap(fn: DatasetLoader) -> DatasetLoader:
        REGISTRY[name] = fn
        return fn

    return wrap


def format_options(choices: list[str], labels: list[str]) -> str:
    return "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices))


def load_questions(name: str, n: int, seed: int) -> list[dict]:
    if name not in REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(REGISTRY)}")
    rows = REGISTRY[name]()
    random.Random(seed).shuffle(rows)
    return rows[:n]


@register("mmlu_pro")
def load_mmlu_pro() -> list[dict]:
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = []
    for i, row in enumerate(ds):
        choices = list(row["options"])
        labels = [chr(65 + j) for j in range(len(choices))]
        question = row["question"]
        rows.append(
            {
                "id": f"mmlu_pro_{row.get('question_id', i)}",
                "question": question + "\n" + format_options(choices, labels),
                "answer": row["answer"],
                "options": labels,
                "choices": choices,
                "raw_question": question,
                "subject": row.get("category", "unknown"),
                "is_open": False,
            }
        )
    return rows


@register("logiqa")
def load_logiqa() -> list[dict]:
    ds = load_dataset("lucasmccabe/logiqa", split="test")
    rows = []
    base_labels = ["A", "B", "C", "D"]
    for i, row in enumerate(ds):
        context = row.get("context", "")
        query = row.get("query", row.get("question", ""))
        choices = list(row.get("options", []))
        if len(choices) < 2:
            continue
        correct = row.get("correct_option", row.get("answer", 0))
        correct = int(correct) if isinstance(correct, str) else correct
        labels = base_labels[: len(choices)]
        raw_question = f"{context}\n\n{query}" if context else query
        rows.append(
            {
                "id": f"logiqa_{i}",
                "question": raw_question + "\n" + format_options(choices, labels),
                "answer": labels[correct],
                "options": labels,
                "choices": choices,
                "raw_question": raw_question,
                "subject": "logic",
                "is_open": False,
            }
        )
    return rows


@register("medqa_usmle")
def load_medqa_usmle() -> list[dict]:
    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    rows = []
    for i, row in enumerate(ds):
        options = row["options"]
        labels = sorted(options.keys())
        choices = [options[label] for label in labels]
        question = row["question"]
        rows.append(
            {
                "id": f"medqa_usmle_{i}",
                "question": question + "\n" + format_options(choices, labels),
                "answer": row["answer_idx"],
                "options": labels,
                "choices": choices,
                "raw_question": question,
                "subject": row.get("meta_info", "medicine"),
                "is_open": False,
            }
        )
    return rows


def _extract_gsm8k_answer(text: str) -> str:
    match = re.search(r"####\s*([^\n]+)", text)
    if match:
        return match.group(1).strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else text.strip()


def _extract_boxed_answer(text: str) -> str:
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return text.strip()
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return text[start : pos - 1].strip()


@register("gsm8k")
def load_gsm8k() -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for i, row in enumerate(ds):
        answer_raw = row["answer"].strip()
        rows.append(
            {
                "id": f"gsm8k_{i}",
                "question": row["question"].strip(),
                "answer": _extract_gsm8k_answer(answer_raw),
                "options": [],
                "choices": [],
                "raw_question": row["question"].strip(),
                "answer_raw": answer_raw,
                "subject": "math",
                "is_open": True,
            }
        )
    return rows


@register("math_hard")
def load_math_hard() -> list[dict]:
    attempts = [
        ("lighteval/MATH-Hard", "default", "train"),
        ("hendrycks/competition_math", "default", "test"),
    ]
    last_error = None
    ds = None
    for path, config, split in attempts:
        try:
            ds = load_dataset(path, config, split=split)
            break
        except Exception as exc:
            last_error = exc
    if ds is None:
        raise RuntimeError(f"Could not load MATH-Hard. Last error: {last_error}")

    rows = []
    for i, row in enumerate(ds):
        question = row.get("problem", row.get("question", "")).strip()
        solution = row.get("solution", row.get("answer", "")).strip()
        rows.append(
            {
                "id": f"math_hard_{i}",
                "question": question,
                "answer": _extract_boxed_answer(solution),
                "options": [],
                "choices": [],
                "raw_question": question,
                "answer_raw": solution,
                "subject": str(row.get("type", row.get("level", "math"))),
                "is_open": True,
            }
        )
    return rows
