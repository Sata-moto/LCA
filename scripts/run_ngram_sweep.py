#!/usr/bin/env python3
"""Run the IO/WS/n-gram/SS/CoT sweep used in the main experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lca.client import LLMClient, LLMConfig
from lca.evaluation import probe_mcq, probe_open
from lca.stats import accuracy, binom_ci_half_width, gap_recovery, mcnemar_p, n_star
from lca.transforms import (
    ngram_shuffle,
    shuffle_sentences,
    shuffle_words,
    strip_answer_declarations,
    strip_final_answer_block,
)

N_VALUES = [1, 2, 3, 5, 8, 12, 20]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True, help="CoT cache JSON produced by generate_cot_cache.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--external-api", action="store_true")
    parser.add_argument("--strip-answer", action="store_true", help="Strip explicit answer declarations before shuffling")
    parser.add_argument("--open-ended", action="store_true")
    parser.add_argument("--no-llm-judge", action="store_true")
    return parser.parse_args()


def stable_seed(*parts: object) -> int:
    data = "::".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def add_ngram_conditions(
    conditions: dict[str, str | None],
    prefix: str,
    source: str,
    item_id: str,
) -> None:
    suffix = "" if not prefix else f"_{prefix}"
    conditions[f"ng_1{suffix}"] = shuffle_words(source, random.Random(stable_seed(item_id, prefix, 1)))
    for n in N_VALUES[1:]:
        conditions[f"ng_{n}{suffix}"] = ngram_shuffle(source, n, random.Random(stable_seed(item_id, prefix, n)))
    conditions[f"ng_inf{suffix}"] = shuffle_sentences(source, random.Random(stable_seed(item_id, prefix, "inf")))


def build_conditions(item: dict, strip_answer: bool, open_ended: bool) -> dict[str, str | None]:
    cot = item["cot"]
    conditions: dict[str, str | None] = {"io": None, "cot": cot}
    if open_ended:
        source = strip_final_answer_block(cot)
        add_ngram_conditions(conditions, "", source, item["id"])
    else:
        stripped = strip_answer_declarations(cot)
        conditions["cot_st"] = stripped
        add_ngram_conditions(conditions, "", cot, item["id"])
        add_ngram_conditions(conditions, "st", stripped, item["id"])
        if strip_answer:
            for key in ["1", "2", "3", "5", "8", "12", "20", "inf"]:
                conditions[f"ng_{key}"] = conditions[f"ng_{key}_st"]
    return conditions


def summarize(rows: list[dict]) -> dict:
    summary = {
        "n": len(rows),
        "acc_io": accuracy(rows, "c_io"),
        "acc_cot": accuracy(rows, "c_cot"),
        "acc_ws": accuracy(rows, "c_ng_1"),
        "acc_ss": accuracy(rows, "c_ng_inf"),
        "n_stats": {},
    }
    has_stripped = "c_ng_1_st" in rows[0]
    if has_stripped:
        summary["acc_cot_st"] = accuracy(rows, "c_cot_st")
        summary["acc_ws_st"] = accuracy(rows, "c_ng_1_st")
        summary["acc_ss_st"] = accuracy(rows, "c_ng_inf_st")
        summary["n_stats_st"] = {}
    for n in N_VALUES:
        acc = accuracy(rows, f"c_ng_{n}")
        summary["n_stats"][str(n)] = {
            "acc": acc,
            "ci95_half_width": binom_ci_half_width(acc, len(rows)),
            "gr": gap_recovery(acc, summary["acc_ws"], summary["acc_ss"]),
            "p_vs_ws": mcnemar_p([r[f"c_ng_{n}"] for r in rows], [r["c_ng_1"] for r in rows]),
            "p_vs_ss": mcnemar_p([r[f"c_ng_{n}"] for r in rows], [r["c_ng_inf"] for r in rows]),
            "p_vs_cot": mcnemar_p([r[f"c_ng_{n}"] for r in rows], [r["c_cot"] for r in rows]),
        }
        if has_stripped:
            acc_st = accuracy(rows, f"c_ng_{n}_st")
            summary["n_stats_st"][str(n)] = {
                "acc": acc_st,
                "ci95_half_width": binom_ci_half_width(acc_st, len(rows)),
                "gr": gap_recovery(acc_st, summary["acc_ws_st"], summary["acc_ss_st"]),
            }
    acc_inf = summary["acc_ss"]
    summary["n_stats"]["inf"] = {
        "acc": acc_inf,
        "ci95_half_width": binom_ci_half_width(acc_inf, len(rows)),
        "gr": 1.0,
    }
    summary["n_star"] = n_star(summary["n_stats"])
    if has_stripped:
        acc_inf_st = summary["acc_ss_st"]
        summary["n_stats_st"]["inf"] = {
            "acc": acc_inf_st,
            "ci95_half_width": binom_ci_half_width(acc_inf_st, len(rows)),
            "gr": 1.0,
        }
        summary["n_star_st"] = n_star(summary["n_stats_st"])
    return summary


def main() -> None:
    args = parse_args()
    items = json.loads(args.cache.read_text())
    client = LLMClient(
        LLMConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            external_api=args.external_api,
        )
    )

    def work(item: dict) -> dict:
        conditions = build_conditions(item, args.strip_answer, args.open_ended)
        if args.open_ended:
            row = probe_open(client, item, conditions, use_llm_judge=not args.no_llm_judge)
        else:
            row = probe_mcq(client, item, conditions)
        row["id"] = item["id"]
        return row

    rows = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, item): item for item in items}
        for done, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if done % 50 == 0 or done == len(items):
                rate = done / max(time.time() - started, 1.0) * 60
                print(f"[ngram] {done}/{len(items)} ({rate:.1f}/min)")

    result = {"config": vars(args), "summary": summarize(rows), "rows": rows}
    save_json(args.out, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
