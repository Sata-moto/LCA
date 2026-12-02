"""Text perturbations used in the LCA experiments."""

from __future__ import annotations

import random
import re


DECIMAL_RE = re.compile(r"(\d)\.(\d)")


def split_sentences(text: str) -> list[str]:
    protected = DECIMAL_RE.sub(r"\1<DOT>\2", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [part.replace("<DOT>", ".").strip() for part in parts if part.strip()]


def shuffle_sentences(text: str, rng: random.Random) -> str:
    sentences = split_sentences(text)
    rng.shuffle(sentences)
    return " ".join(sentences)


def shuffle_words(text: str, rng: random.Random) -> str:
    words = text.split()
    rng.shuffle(words)
    return " ".join(words)


def sample_random_text(target_words: int, rng: random.Random, pool: list[str]) -> str:
    if not pool:
        filler = (
            "The study of natural phenomena involves many fields of inquiry. "
            "Historical records describe several related developments over time. "
            "Different explanations have been proposed for these observations. "
        )
        words = (filler * (target_words // 25 + 2)).split()
        rng.shuffle(words)
        return " ".join(words[:target_words])
    words = []
    while len(words) < target_words:
        words.extend(rng.choice(pool).split())
    return " ".join(words[:target_words])


def ngram_shuffle(text: str, n: int, rng: random.Random) -> str:
    if n <= 1:
        return shuffle_words(text, rng)
    words = text.split()
    chunks = [words[i : i + n] for i in range(0, len(words), n)]
    rng.shuffle(chunks)
    return " ".join(word for chunk in chunks for word in chunk)


STRIP_PATTERNS = [
    re.compile(r"(?i)(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*\*?\*?\s*[A-J]"),
    re.compile(r"(?i)(?:therefore|thus|hence|so)\s*,?\s*(?:the\s+)?answer\s+is"),
    re.compile(r"(?i)\*?\*?(?:final\s+)?answer\*?\*?\s*:"),
    re.compile(r"(?i)(?:option|choice)\s+[A-J]\s+is\s+(?:the\s+)?(?:correct|best|right)"),
    re.compile(r"(?i)the\s+(?:correct|best|right)\s+(?:option|choice|answer)\s+is\s+[A-J]"),
    re.compile(r"(?m)^\s*\*?\*?[A-J]\*?\*?\.?\s*$"),
    re.compile(r"(?i)\\boxed\{([A-J])\}"),
]


def strip_answer_declarations(text: str) -> str:
    kept = []
    for sentence in split_sentences(text):
        if not any(pattern.search(sentence) for pattern in STRIP_PATTERNS):
            kept.append(sentence)
    stripped = " ".join(kept).strip()
    return stripped or text


def strip_final_answer_block(text: str) -> str:
    """Remove a final answer/conclusion block from open-ended rationales."""
    def is_marker(line: str) -> bool:
        cleaned = re.sub(r"[#\*_`\s:]+", " ", line).strip().lower()
        return cleaned in {
            "answer",
            "final answer",
            "conclusion",
            "final conclusion",
            "result",
        }

    lines = text.splitlines()
    cut = None
    for idx in range(len(lines) - 1, -1, -1):
        if is_marker(lines[idx]):
            cut = idx
            break
    if cut is not None:
        stripped = "\n".join(lines[:cut]).rstrip()
        return stripped or text

    nonempty = [idx for idx, line in enumerate(lines) if line.strip()]
    if not nonempty:
        return text
    last = nonempty[-1]
    stripped = "\n".join(lines[:last]).rstrip()
    return stripped or text


def tail_prefix(text: str, keep_frac: float) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return text
    n_keep = max(1, round(len(sentences) * keep_frac))
    return " ".join(sentences[:n_keep])


def concept_text(concepts: list[str]) -> str:
    return "\n".join(f"- {concept}" for concept in concepts)


def shuffle_concept_order(concepts: list[str], rng: random.Random) -> list[str]:
    out = list(concepts)
    rng.shuffle(out)
    return out


def intra_shuffle_concepts(concepts: list[str], rng: random.Random) -> list[str]:
    out = []
    for concept in concepts:
        words = concept.split()
        rng.shuffle(words)
        out.append(" ".join(words))
    return out


def concept_word_shuffle(concepts: list[str], rng: random.Random) -> list[str]:
    words = " ".join(concepts).split()
    rng.shuffle(words)
    out = []
    pos = 0
    for concept in concepts:
        size = len(concept.split())
        out.append(" ".join(words[pos : pos + size]))
        pos += size
    return out


def remove_option_references(text: str) -> str:
    text = re.sub(r"\b(?:option|choice)\s+[A-J]\b", "", text, flags=re.I)
    text = re.sub(r"\b[A-J]\b(?=[\s,.]|$)", "", text)
    return re.sub(r"\s+", " ", text).strip() or text


def _tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[\w.,'%$-]+|[^\w\s]", text, re.UNICODE)


def remove_answer_keywords(concept_text: str, correct_option_text: str) -> str:
    option_tokens = {
        token.lower()
        for token in _tokenize_simple(correct_option_text)
        if len(token) >= 2 and not token.isspace()
    }
    if not option_tokens:
        return concept_text
    kept = [
        word
        for word in concept_text.split()
        if word.lower().strip(".,;:!?'\"") not in option_tokens
    ]
    return " ".join(kept) if kept else concept_text


def swap_answer_keywords(concept_text: str, correct_option_text: str, wrong_option_text: str) -> str:
    correct = [token for token in _tokenize_simple(correct_option_text) if len(token) >= 2]
    wrong = [token for token in _tokenize_simple(wrong_option_text) if len(token) >= 2]
    if not correct or not wrong:
        return concept_text
    replacements = {
        token.lower(): wrong[idx % len(wrong)]
        for idx, token in enumerate(correct)
    }
    out = []
    for word in concept_text.split():
        key = word.lower().strip(".,;:!?'\"")
        out.append(replacements.get(key, word))
    return " ".join(out)


def random_mask(text: str, frac: float, rng: random.Random, mask_token: str = "[MASK]") -> str:
    words = text.split()
    if not words:
        return text
    n_mask = max(1, round(len(words) * frac))
    indices = list(range(len(words)))
    rng.shuffle(indices)
    for idx in indices[:n_mask]:
        words[idx] = mask_token
    return " ".join(words)
