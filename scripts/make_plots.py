#!/usr/bin/env python3
"""Generate compact diagnostic plots from experiment JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ngram-json", type=Path)
    parser.add_argument("--mechanism-json", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def plot_ngram(path: Path, out_dir: Path) -> None:
    summary = json.loads(path.read_text())["summary"]
    xs = [1, 2, 3, 5, 8, 12, 20]
    acc = [summary["n_stats"][str(x)]["acc"] * 100 for x in xs]
    gr = [summary["n_stats"][str(x)]["gr"] for x in xs]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    axes[0].plot(xs, acc, marker="o", color="#2166AC")
    axes[0].axhline(summary["acc_ss"] * 100, color="#777777", lw=1, ls="--", label="SS")
    axes[0].set_xlabel("n-gram window")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(frameon=False)
    axes[1].plot(xs, gr, marker="o", color="#762A83")
    axes[1].axhline(0.5, color="#777777", lw=1, ls="--")
    axes[1].set_xlabel("n-gram window")
    axes[1].set_ylabel("Gap recovery")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "ngram_sweep.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mechanism(path: Path, out_dir: Path) -> None:
    summary = json.loads(path.read_text())["summary"]
    layers = [int(layer) for layer in summary["layer_recovery"]]
    recovery = [summary["layer_recovery"][str(layer)] for layer in layers]
    pos_labels = ["pos1", "pos2", "pos3"]
    pos_vals = [summary["position_recovery"][key] for key in pos_labels]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    axes[0].plot(layers, recovery, marker="o", color="#2166AC")
    axes[0].axhline(1.0, color="#777777", lw=1, ls="--")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("WS -> n=3 recovery")
    axes[1].bar(pos_labels, pos_vals, color=["#92C5DE", "#F4A582", "#B2ABD2"], edgecolor="#BBBBBB")
    axes[1].set_title(f"Layer {summary['position_layer']}")
    axes[1].set_ylabel("Recovery")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "mechanistic_patching.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.ngram_json:
        plot_ngram(args.ngram_json, args.out_dir)
    if args.mechanism_json:
        plot_mechanism(args.mechanism_json, args.out_dir)


if __name__ == "__main__":
    main()
