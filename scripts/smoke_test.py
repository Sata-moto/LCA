#!/usr/bin/env python3
"""Offline smoke test for importability and deterministic transforms."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lca.client import parse_option
from lca.stats import gap_recovery, n_star
from lca.transforms import ngram_shuffle, shuffle_sentences, shuffle_words, strip_answer_declarations


def main() -> None:
    text = "First, A implies B. Therefore, B holds. The answer is C."
    assert "answer is" not in strip_answer_declarations(text).lower()
    assert sorted(shuffle_words(text, random.Random(1)).split()) == sorted(text.split())
    assert sorted(ngram_shuffle(text, 3, random.Random(1)).split()) == sorted(text.split())
    assert shuffle_sentences("A. B. C.", random.Random(1))
    assert parse_option("Reasoning. Final answer: C", ["A", "B", "C", "D"]) == "C"
    stats = {
        "1": {"gr": 0.0},
        "2": {"gr": 0.2},
        "3": {"gr": 0.7},
        "5": {"gr": 0.9},
    }
    assert n_star(stats) == 3
    assert abs(gap_recovery(0.7, 0.5, 0.9) - 0.5) < 1e-9
    print("smoke test passed")


if __name__ == "__main__":
    main()
