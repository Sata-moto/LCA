#!/usr/bin/env python3
"""Causal residual patching for the LCA n=3 effect.

This is the compact version of the mechanistic analysis used in the paper:
for each item, construct length- and multiset-matched WS and n=3 token
conditions, run both through the same chat template, capture n=3 residual
states, and patch them into the WS forward pass at the same absolute rationale
positions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lca.transforms import split_sentences, strip_answer_declarations

ASK = "What is the answer? Reply with only the letter."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True, help="HuggingFace model id or local path")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-items", type=int, default=300)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--layers", default="", help="1-based layer list. If omitted, use --layer-fractions.")
    parser.add_argument("--layer-fractions", default="0.125,0.25,0.375,0.5,0.625,0.75")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    return parser.parse_args()


def stable_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("::".join(map(str, parts)).encode()).digest()[:8], "big")


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def mean(values: list[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return sum(vals) / len(vals) if vals else None


def build_template_parts(tokenizer, question: str) -> tuple[list[int], list[int]]:
    sentinel = "LCA_RATIONALE_SENTINEL_83F10B"
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": question},
        {"role": "assistant", "content": sentinel},
        {"role": "user", "content": ASK},
    ]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if rendered.count(sentinel) != 1:
        raise RuntimeError("Could not isolate rationale sentinel in chat template.")
    before, after = rendered.split(sentinel)
    return tokenizer.encode(before, add_special_tokens=False), tokenizer.encode(after, add_special_tokens=False)


def token_conditions(tokenizer, item: dict) -> tuple[dict[str, list[int]], dict[str, int]]:
    text = strip_answer_declarations(item["cot"])
    sentence_chunks = [
        tokenizer.encode(sentence + "\n", add_special_tokens=False)
        for sentence in split_sentences(text)
    ]
    sentence_chunks = [chunk for chunk in sentence_chunks if chunk]
    cot_ids = [tok for chunk in sentence_chunks for tok in chunk]
    if len(cot_ids) < 12:
        raise RuntimeError("Rationale too short after stripping.")

    ws_ids = list(cot_ids)
    random.Random(stable_seed(item["id"], "ws_tokens")).shuffle(ws_ids)

    chunks = [cot_ids[i : i + 3] for i in range(0, len(cot_ids), 3)]
    order = list(range(len(chunks)))
    random.Random(stable_seed(item["id"], "n3_tokens")).shuffle(order)
    n3_ids = [tok for idx in order for tok in chunks[idx]]

    if len(ws_ids) != len(n3_ids) or sorted(ws_ids) != sorted(n3_ids):
        raise RuntimeError("WS and n=3 are not length/multiset matched.")
    return {"ws": ws_ids, "n3": n3_ids}, {"rationale_tokens": len(cot_ids)}


def layer_numbers(model, explicit: str, fractions: str) -> list[int]:
    total = len(decoder_layers(model))
    if explicit.strip():
        return [int(part) for part in explicit.split(",") if part.strip()]
    out = []
    for part in fractions.split(","):
        if not part.strip():
            continue
        layer = round(float(part) * total)
        out.append(max(1, min(total, layer)))
    return sorted(set(out))


def decoder(model):
    base = model.model
    return base.language_model if hasattr(base, "language_model") else base


def decoder_layers(model):
    return list(decoder(model).layers)


def hidden_from_output(output):
    return output[0] if isinstance(output, tuple) else output


def replace_output(output, hidden):
    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden


class Patcher:
    def __init__(self, model, tokenizer, max_length: int):
        import torch

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.dec = decoder(model)
        self.layers = decoder_layers(model)
        self.max_length = max_length
        self.device = next(self.dec.embed_tokens.parameters()).device
        self.head_device = next(model.lm_head.parameters()).device

    def option_ids(self, options: list[str]) -> list[int]:
        ids = []
        for option in options:
            encoded = self.tokenizer.encode(option, add_special_tokens=False)
            if len(encoded) != 1:
                raise RuntimeError(f"Option {option!r} is not a single token: {encoded}")
            ids.append(encoded[0])
        return ids

    def metric_from_hidden(self, hidden, options: list[str], answer: str) -> dict[str, Any]:
        if hidden.device != self.head_device:
            hidden = hidden.to(self.head_device)
        logits = self.model.lm_head(hidden)[0]
        option_ids = self.torch.tensor(self.option_ids(options), device=logits.device)
        values = logits.index_select(0, option_ids).float().cpu()
        answer_idx = options.index(answer)
        wrong = self.torch.ones(len(options), dtype=self.torch.bool)
        wrong[answer_idx] = False
        margin = values[answer_idx] - self.torch.logsumexp(values[wrong], dim=0)
        pred = options[int(values.argmax())]
        return {"margin": float(margin), "pred": pred, "correct": int(pred == answer)}

    def score(self, ids: list[int], options: list[str], answer: str, hooks: list | None = None) -> dict[str, Any]:
        if len(ids) > self.max_length:
            raise RuntimeError(f"Prompt length {len(ids)} exceeds max length {self.max_length}.")
        tensor = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        handles = []
        if hooks:
            handles = [module.register_forward_hook(hook) for module, hook in hooks]
        try:
            with self.torch.inference_mode():
                output = self.dec(input_ids=tensor, use_cache=False, return_dict=True)
                hidden = self.dec.norm(output.last_hidden_state[:, -1, :])
                return self.metric_from_hidden(hidden, options, answer)
        finally:
            for handle in handles:
                handle.remove()

    def capture_layer_positions(self, ids: list[int], layer: int, positions: list[int], options: list[str], answer: str):
        captured = {}
        pos = self.torch.tensor(positions, dtype=self.torch.long)

        def hook(_module, _inputs, output):
            hidden = hidden_from_output(output)
            captured["value"] = hidden[:, pos.to(hidden.device), :].detach().float().cpu()

        metric = self.score(ids, options, answer, [(self.layers[layer - 1], hook)])
        return metric, captured["value"]

    def patch_layer_positions(
        self,
        ids: list[int],
        replacement,
        layer: int,
        positions: list[int],
        options: list[str],
        answer: str,
    ) -> dict[str, Any]:
        pos = self.torch.tensor(positions, dtype=self.torch.long)

        def hook(_module, _inputs, output):
            hidden = hidden_from_output(output)
            patched = hidden.clone()
            patched[:, pos.to(hidden.device), :] = replacement.to(hidden.device, dtype=hidden.dtype)
            return replace_output(output, patched)

        return self.score(ids, options, answer, [(self.layers[layer - 1], hook)])


def position_groups(start: int, length: int) -> dict[str, list[int]]:
    positions = list(range(start, start + length))
    return {
        "all": positions,
        "pos1": [p for i, p in enumerate(positions) if i % 3 == 0],
        "pos2": [p for i, p in enumerate(positions) if i % 3 == 1],
        "pos3": [p for i, p in enumerate(positions) if i % 3 == 2],
    }


def process_item(patcher: Patcher, item: dict, layers: list[int]) -> dict[str, Any]:
    before, after = build_template_parts(patcher.tokenizer, item["question"])
    conds, meta = token_conditions(patcher.tokenizer, item)
    budget = patcher.max_length - len(before) - len(after)
    if len(conds["ws"]) > budget:
        raise RuntimeError("Prompt exceeds max length.")
    ids = {
        name: before + rationale + after
        for name, rationale in conds.items()
    }
    start = len(before)
    groups = position_groups(start, len(conds["ws"]))
    ws = patcher.score(ids["ws"], item["options"], item["answer"])
    n3 = patcher.score(ids["n3"], item["options"], item["answer"])
    denom = n3["margin"] - ws["margin"]
    layer_results = {}
    position_results = {}
    for layer in layers:
        _, n3_states = patcher.capture_layer_positions(
            ids["n3"], layer, groups["all"], item["options"], item["answer"]
        )
        patched = patcher.patch_layer_positions(
            ids["ws"], n3_states, layer, groups["all"], item["options"], item["answer"]
        )
        layer_results[str(layer)] = {
            "margin": patched["margin"],
            "recovery": None if abs(denom) < 1e-9 else (patched["margin"] - ws["margin"]) / denom,
        }
        # Block-position asymmetry is usually reported at the middle selected layer.
        if layer == layers[len(layers) // 2]:
            position_results[str(layer)] = {}
            for group_name in ["pos1", "pos2", "pos3"]:
                group_positions = groups[group_name]
                idx = [groups["all"].index(pos) for pos in group_positions]
                replacement = n3_states[:, idx, :]
                patched_pos = patcher.patch_layer_positions(
                    ids["ws"], replacement, layer, group_positions, item["options"], item["answer"]
                )
                position_results[str(layer)][group_name] = {
                    "margin": patched_pos["margin"],
                    "recovery": None if abs(denom) < 1e-9 else (patched_pos["margin"] - ws["margin"]) / denom,
                }
    return {
        "id": item["id"],
        "answer": item["answer"],
        "meta": meta,
        "ws": ws,
        "n3": n3,
        "layer_patching": layer_results,
        "position_patching": position_results,
    }


def summarize(rows: list[dict], layers: list[int]) -> dict[str, Any]:
    summary = {
        "n": len(rows),
        "behavior": {
            "ws_acc": mean([row["ws"]["correct"] for row in rows]),
            "n3_acc": mean([row["n3"]["correct"] for row in rows]),
            "critical": sum(row["ws"]["correct"] == 0 and row["n3"]["correct"] == 1 for row in rows),
        },
        "layer_recovery": {},
        "position_recovery": {},
    }
    for layer in layers:
        summary["layer_recovery"][str(layer)] = mean(
            [row["layer_patching"][str(layer)]["recovery"] for row in rows]
        )
    mid = str(layers[len(layers) // 2])
    for group in ["pos1", "pos2", "pos3"]:
        summary["position_recovery"][group] = mean(
            [
                row["position_patching"].get(mid, {}).get(group, {}).get("recovery")
                for row in rows
            ]
        )
    summary["position_layer"] = int(mid)
    return summary


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()
    patcher = Patcher(model, tokenizer, args.max_length)
    layers = layer_numbers(model, args.layers, args.layer_fractions)
    items = json.loads(args.cache.read_text())[: args.max_items]

    rows = []
    errors = 0
    for idx, item in enumerate(items, 1):
        try:
            rows.append(process_item(patcher, item, layers))
        except Exception as exc:
            errors += 1
            print(f"[skip] {item.get('id', idx)}: {exc}", flush=True)
        if idx % 20 == 0 or idx == len(items):
            print(f"[patch] {idx}/{len(items)} kept={len(rows)} errors={errors}", flush=True)
    result = {"config": vars(args), "layers": layers, "summary": summarize(rows, layers), "rows": rows}
    save_json(args.out, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
