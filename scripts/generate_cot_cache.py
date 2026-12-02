#!/usr/bin/env python3
"""Generate reusable CoT rationale caches."""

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
from lca.datasets import load_questions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "cot_cache")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--external-api", action="store_true")
    return parser.parse_args()


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    out_path = args.out_dir / args.dataset / f"seed{args.seed}.json"
    if out_path.exists():
        cached = json.loads(out_path.read_text())
        if len(cached) >= args.n:
            print(f"[cache] {out_path} ({len(cached)} rows)")
            return

    items = load_questions(args.dataset, args.n, args.seed)
    client = LLMClient(
        LLMConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            external_api=args.external_api,
        )
    )

    def work(item: dict) -> dict:
        cot = client.generate_cot(item["question"], max_tokens=args.max_tokens)
        return {**item, "cot": cot, "cot_words": len(cot.split())}

    rows = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, item): item for item in items}
        for done, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if done % 50 == 0 or done == len(items):
                rate = done / max(time.time() - started, 1.0) * 60
                print(f"[cot] {done}/{len(items)} ({rate:.1f}/min)")
    save_json(out_path, rows)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
