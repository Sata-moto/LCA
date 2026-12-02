"""Small statistical helpers."""

from __future__ import annotations

import math


def accuracy(rows: list[dict], key: str) -> float:
    if not rows:
        return float("nan")
    return sum(int(row[key]) for row in rows) / len(rows)


def binom_ci_half_width(p: float, n: int) -> float:
    if n <= 0 or math.isnan(p):
        return float("nan")
    return 1.96 * math.sqrt(max(p * (1.0 - p), 0.0) / n)


def gap_recovery(acc_n: float, acc_ws: float, acc_ss: float) -> float:
    denom = acc_ss - acc_ws
    if abs(denom) < 1e-12:
        return 0.0
    return (acc_n - acc_ws) / denom


def n_star(stats: dict[str, dict], threshold: float = 0.5) -> int | None:
    for n in [1, 2, 3, 5, 8, 12, 20]:
        if stats[str(n)]["gr"] >= threshold:
            return n
    return None


def mcnemar_p(a: list[int], b: list[int]) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes."""
    n01 = sum(int(x == 0 and y == 1) for x, y in zip(a, b))
    n10 = sum(int(x == 1 and y == 0) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * prob)
