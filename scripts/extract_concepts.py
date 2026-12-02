#!/usr/bin/env python3
"""Extract sentence-level concept phrases from cached CoT rationales."""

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
from lca.transforms import split_sentences, strip_answer_declarations

PROMPT = (
    "Extract the core factual claim from the following reasoning sentence. "
    "Output only a short phrase of 5-15 words containing the key entities, "
    "domain terms, and relations. Do not include any final answer statement.\n\n"
    "Sentence: {sentence}\nCore concept:"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--external-api", action="store_true")
    return parser.parse_args()


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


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

    def extract_sentence(sentence: str) -> str:
        choices = client.chat(
            [
                {"role": "system", "content": "You extract compact concept phrases."},
                {"role": "user", "content": PROMPT.format(sentence=sentence)},
            ],
            max_tokens=48,
        )
        return (choices[0].message.content or "").strip()

    def work(item: dict) -> tuple[str, dict]:
        sentences = [
            sentence
            for sentence in split_sentences(strip_answer_declarations(item["cot"]))
            if len(sentence.split()) >= 5
        ]
        concepts = []
        for sentence in sentences:
            try:
                concept = extract_sentence(sentence)
            except Exception:
                concept = sentence[:120]
            if concept:
                concepts.append(concept)
        return item["id"], {
            "concepts": concepts,
            "text": "\n".join(f"- {concept}" for concept in concepts),
            "n_sents": len(sentences),
            "n_concepts": len(concepts),
        }

    out = {}
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, item): item for item in items}
        for done, future in enumerate(as_completed(futures), 1):
            item_id, row = future.result()
            out[item_id] = row
            if done % 50 == 0 or done == len(items):
                rate = done / max(time.time() - started, 1.0) * 60
                print(f"[concepts] {done}/{len(items)} ({rate:.1f}/min)")
    save_json(args.out, out)
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
