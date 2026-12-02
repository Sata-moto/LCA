#!/usr/bin/env python3
"""Direct-CoT baseline: one response contains rationale and final option."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lca.client import LLMClient, LLMConfig
from lca.stats import accuracy, mcnemar_p


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--rationale-results", type=Path, required=True, help="Output JSON from run_ngram_sweep.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--external-api", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=4096)
    return parser.parse_args()


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    items = json.loads(args.cache.read_text())
    rationale = json.loads(args.rationale_results.read_text())["rows"]
    rationale_by_id = {row["id"]: row for row in rationale}
    client = LLMClient(
        LLMConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            external_api=args.external_api,
        )
    )

    def work(item: dict) -> dict:
        pred, response = client.direct_cot_answer(item["question"], item["options"], max_tokens=args.max_tokens)
        return {
            "id": item["id"],
            "answer": item["answer"],
            "best_direct_cot": pred,
            "c_direct_cot": int(pred == item["answer"]),
            "parsed": pred is not None,
            "response": response,
        }

    rows = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, item): item for item in items}
        for done, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if done % 50 == 0 or done == len(items):
                rate = done / max(time.time() - started, 1.0) * 60
                print(f"[direct-cot] {done}/{len(items)} ({rate:.1f}/min)")

    paired = [row for row in rows if row["id"] in rationale_by_id]
    direct = [row["c_direct_cot"] for row in paired]
    rat = [rationale_by_id[row["id"]]["c_cot"] for row in paired]
    summary = {
        "n": len(paired),
        "acc_direct_cot": sum(direct) / len(direct),
        "acc_rationale_cot": sum(rat) / len(rat),
        "delta_rationale_minus_direct": (sum(rat) - sum(direct)) / len(direct),
        "parse_rate": sum(bool(row["parsed"]) for row in paired) / len(paired),
        "p_mcnemar": mcnemar_p(direct, rat),
    }
    save_json(args.out, {"config": vars(args), "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
