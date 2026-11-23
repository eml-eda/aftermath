#!/usr/bin/env python3
"""Plot fake KV quantization PPL against KV-cache size."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from transformers import AutoConfig

from aftermath_kv.reporting.utils import set_style

COLORS = set_style()
STYLES = {
    "standard": {"color": COLORS["palette"][4], "marker": "s", "label": "Standard Attention"},
    "eigen": {"color": COLORS["palette"][3], "marker": "o", "label": "EigenAttention"},
    "learned_qr": {"color": COLORS["palette"][1], "marker": "^", "label": "LearnedQR"},
}


def parse_include(value: str) -> list[str]:
    models = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [model for model in models if model not in STYLES]
    if unknown:
        raise ValueError(f"Unknown model(s) in --include: {', '.join(unknown)}")
    if not models:
        raise ValueError("--include must contain at least one model")
    return models


def load_rows(input_csv: Path) -> list[dict]:
    with open(input_csv, newline="") as f:
        return list(csv.DictReader(f))


def load_baseline_json(path: str) -> tuple[float, float]:
    with open(path) as f:
        data = json.load(f)

    ratio = data.get("compression", {}).get("ratio")
    if ratio is None:
        raise ValueError(f"Missing compression.ratio in baseline JSON: {path}")

    ppl = data.get("ppl", {})
    if not ppl:
        raise ValueError(f"Missing ppl block in baseline JSON: {path}")

    return float(ratio), float(next(iter(ppl.values())))


def original_kv_gb(model_path: str, cache_dir: str | None, seqlen: int, batch_size: int) -> float:
    config = AutoConfig.from_pretrained(model_path, cache_dir=cache_dir)
    num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = config.hidden_size // config.num_attention_heads
    elements = batch_size * seqlen * config.num_hidden_layers * 2 * num_kv_heads * head_dim
    bytes_fp16 = elements * 2
    return bytes_fp16 / (1024**3)


def prepare_points(
    rows: list[dict],
    cache_dir: str | None,
    seqlen: int,
    batch_size: int,
    include: list[str],
) -> dict:
    config_cache = {}
    points = defaultdict(list)

    for row in rows:
        model = row["model"]
        if model not in include:
            continue

        model_path = row["model_path"]
        if model_path not in config_cache:
            config_cache[model_path] = original_kv_gb(model_path, cache_dir, seqlen, batch_size)

        kv_gb = config_cache[model_path] * float(row["effective_kv_ratio"])
        points[model].append((kv_gb, float(row["ppl"]), int(row["bits"])))

    for model_points in points.values():
        model_points.sort(key=lambda x: x[0])
    return dict(points)


def prepare_baseline_points(
    rows: list[dict],
    cache_dir: str | None,
    seqlen: int,
    batch_size: int,
    include: list[str],
    baseline_paths: dict[str, str],
) -> dict:
    model_paths = {}
    for row in rows:
        model = row["model"]
        if model in include and model not in model_paths:
            model_paths[model] = row["model_path"]

    baselines = {}
    for model, path in baseline_paths.items():
        if not path or model not in include:
            continue
        if model not in model_paths:
            print(f"Warning: cannot plot {model} FP16 baseline without a CSV row for that model")
            continue

        ratio, ppl = load_baseline_json(path)
        kv_gb = original_kv_gb(model_paths[model], cache_dir, seqlen, batch_size) * ratio
        baselines[model] = (kv_gb, ppl)

    return baselines


def plot(points: dict, baselines: dict, output_dir: Path, name: str, include: list[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.6))

    for model in include:
        if model not in points:
            continue

        style = STYLES[model]
        xs = [p[0] for p in points[model]]
        ys = [p[1] for p in points[model]]
        bits = [p[2] for p in points[model]]

        ax.plot(
            xs,
            ys,
            color=style["color"],
            marker=style["marker"],
            markersize=6,
            linewidth=2,
            label=style["label"],
            alpha=0.9,
        )
        for x, y, b in zip(xs, ys, bits, strict=False):
            ax.annotate(f"{b}b", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)

        if model in baselines:
            base_x, base_y = baselines[model]
            ax.scatter(
                [base_x],
                [base_y],
                color=style["color"],
                marker="X",
                s=72,
                edgecolor="#222222",
                linewidth=0.7,
                label=f"{style['label']} FP16 baseline",
                zorder=4,
            )

    ax.set_xlabel("KV Cache Size (GB)", fontsize=13, labelpad=10)
    ax.set_ylabel("Perplexity", fontsize=13, labelpad=10)
    # ax.set_title("KV Quantization", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10, frameon=False, loc="best")
    ax.grid(True, alpha=0.2, axis="y", linestyle="-", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(labelsize=12)

    plt.tight_layout()
    plt.savefig(output_dir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(output_dir / f"{name}.pdf", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot fake quantization PPL vs KV-cache size.")
    parser.add_argument("--input_csv", type=str, required=True, help="Path to quantization_results.csv")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument(
        "--include",
        type=str,
        default="standard,eigen,learned_qr",
        help="Comma-separated models to plot: standard,eigen,learned_qr",
    )
    parser.add_argument(
        "--quant_scheme",
        type=str,
        default="",
        help="Optional filter, e.g. asymmetric_per_head. Rows without this column are treated as symmetric.",
    )
    parser.add_argument("--standard_baseline_json", type=str, default="", help="Optional FP16 baseline JSON for Standard Attention")
    parser.add_argument("--eigen_baseline_json", type=str, default="", help="Optional FP16 baseline JSON for EigenAttention")
    parser.add_argument("--learned_qr_baseline_json", type=str, default="", help="Optional FP16 baseline JSON for LearnedQR")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--group_size", type=int, default=None, help="Optional group-size filter")
    parser.add_argument("--output_dir", type=str, default="images/quantization")
    parser.add_argument("--name", type=str, default="quantization_ppl")
    return parser


def main() -> None:
    args = setup_parser().parse_args()
    include = parse_include(args.include)
    rows = load_rows(Path(args.input_csv))
    if not rows:
        raise ValueError(f"No rows found in {args.input_csv}")
    if args.quant_scheme:
        rows = [row for row in rows if row.get("quant_scheme", "symmetric") == args.quant_scheme]
        if not rows:
            raise ValueError(f"No rows found for quant_scheme={args.quant_scheme}")
    if args.group_size is not None:
        rows = [row for row in rows if int(row.get("group_size", -1)) == args.group_size]
        if not rows:
            raise ValueError(f"No rows found for group_size={args.group_size}")

    points = prepare_points(rows, args.cache_dir, args.seqlen, args.batch_size, include)
    if not points:
        raise ValueError(f"No plottable rows found for --include={args.include}")
    present_models = set(points)
    missing = [model for model in include if model not in present_models]
    if missing:
        print(f"Warning: missing model rows in CSV: {', '.join(missing)}")

    baselines = prepare_baseline_points(
        rows,
        args.cache_dir,
        args.seqlen,
        args.batch_size,
        include,
        {
            "standard": args.standard_baseline_json,
            "eigen": args.eigen_baseline_json,
            "learned_qr": args.learned_qr_baseline_json,
        },
    )

    plot(points, baselines, Path(args.output_dir), args.name, include)


if __name__ == "__main__":
    main()
