#!/usr/bin/env python3
"""Run compact control experiments: answer stripping, tail sweep, and concepts."""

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
from lca.evaluation import probe_mcq
from lca.stats import accuracy, mcnemar_p
from lca.transforms import (
    concept_text,
    concept_word_shuffle,
    intra_shuffle_concepts,
    ngram_shuffle,
    random_mask,
    remove_answer_keywords,
    remove_option_references,
    sample_random_text,
    shuffle_concept_order,
    shuffle_sentences,
    strip_answer_declarations,
    swap_answer_keywords,
    tail_prefix,
)


TAIL_FRACS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--external-api", action="store_true")
    parser.add_argument("--concept-cache", type=Path, help="Optional JSON mapping item id -> {'concepts': [...]}")
    parser.add_argument("--wiki-pool", type=Path, help="Optional JSON list of Wikipedia/control paragraphs")
    parser.add_argument("--qstem-ngram", type=int, default=3)
    return parser.parse_args()


def stable_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("::".join(map(str, parts)).encode()).digest()[:8], "big")


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def summarize(rows: list[dict]) -> dict:
    keys = [key[2:] for key in rows[0] if key.startswith("c_")]
    out = {"n": len(rows), "accuracy": {key: accuracy(rows, f"c_{key}") for key in keys}}
    if "st_ss" in keys and "cot" in keys:
        out["p_st_ss_vs_cot"] = mcnemar_p([r["c_st_ss"] for r in rows], [r["c_cot"] for r in rows])
    if "con" in keys and "cot" in keys:
        out["p_con_vs_cot"] = mcnemar_p([r["c_con"] for r in rows], [r["c_cot"] for r in rows])
    return out


def option_lines(item: dict) -> str:
    return "\n".join(f"{label}. {choice}" for label, choice in zip(item["options"], item["choices"]))


def main() -> None:
    args = parse_args()
    items = json.loads(args.cache.read_text())
    concept_map = json.loads(args.concept_cache.read_text()) if args.concept_cache else {}
    wiki_pool = json.loads(args.wiki_pool.read_text()) if args.wiki_pool else []
    client = LLMClient(
        LLMConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            external_api=args.external_api,
        )
    )

    def work(item: dict) -> dict:
        rng = random.Random(stable_seed(item["id"], "controls"))
        cot = item["cot"]
        stripped = strip_answer_declarations(cot)
        conditions: dict[str, str | None] = {
            "io": None,
            "cot": cot,
            "ss": shuffle_sentences(cot, random.Random(rng.randrange(10**9))),
            "st": stripped,
            "st_ss": shuffle_sentences(stripped, random.Random(rng.randrange(10**9))),
        }
        for frac in TAIL_FRACS:
            key = f"p{int(frac * 100)}"
            prefix = tail_prefix(cot, frac)
            conditions[f"tail_{key}"] = prefix
            conditions[f"tail_ss_{key}"] = shuffle_sentences(prefix, random.Random(rng.randrange(10**9)))

        concepts = concept_map.get(item["id"], {}).get("concepts", [])
        if concepts:
            con = concept_text(concepts)
            answer_index = item["options"].index(item["answer"])
            correct_choice = item["choices"][answer_index]
            wrong_choices = [
                choice
                for i, choice in enumerate(item["choices"])
                if item["options"][i] != item["answer"]
            ]
            wrong_choice = wrong_choices[0] if wrong_choices else ""
            con_is = intra_shuffle_concepts(concepts, random.Random(rng.randrange(10**9)))
            conditions.update(
                {
                    "con": con,
                    "con_ss": concept_text(shuffle_concept_order(concepts, random.Random(rng.randrange(10**9)))),
                    "con_is": concept_text(con_is),
                    "con_is_ss": concept_text(shuffle_concept_order(con_is, random.Random(rng.randrange(10**9)))),
                    "con_ws": concept_text(concept_word_shuffle(concepts, random.Random(rng.randrange(10**9)))),
                    "akr": remove_answer_keywords(con, correct_choice),
                    "aks": swap_answer_keywords(con, correct_choice, wrong_choice),
                    "orr": remove_option_references(con),
                    "rm30": random_mask(con, 0.3, random.Random(rng.randrange(10**9))),
                    "rm50": random_mask(con, 0.5, random.Random(rng.randrange(10**9))),
                }
            )
        row = probe_mcq(client, item, conditions)
        if wiki_pool:
            wiki = sample_random_text(len(cot.split()), random.Random(rng.randrange(10**9)), wiki_pool)
            probs, pred = client.mcq_distribution(item["question"], wiki, item["options"])
            row["best_wiki"] = pred
            row["c_wiki"] = int(pred == item["answer"])
            row["p_wiki"] = float(probs.get(item["answer"], 0.0))
        if item.get("raw_question") and item.get("choices"):
            shuffled_stem = ngram_shuffle(
                item["raw_question"],
                args.qstem_ngram,
                random.Random(rng.randrange(10**9)),
            )
            qstem_question = shuffled_stem + "\n" + option_lines(item)
            probs, pred = client.mcq_distribution(qstem_question, None, item["options"])
            key = f"qstem_ng{args.qstem_ngram}"
            row[f"best_{key}"] = pred
            row[f"c_{key}"] = int(pred == item["answer"])
            row[f"p_{key}"] = float(probs.get(item["answer"], 0.0))
        return row

    rows = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, item): item for item in items}
        for done, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if done % 50 == 0 or done == len(items):
                rate = done / max(time.time() - started, 1.0) * 60
                print(f"[controls] {done}/{len(items)} ({rate:.1f}/min)")
    result = {"config": vars(args), "summary": summarize(rows), "rows": rows}
    save_json(args.out, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
