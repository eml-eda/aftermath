#!/usr/bin/env python3
"""Plot the six-method Qwen3 overview with multi-seed uncertainty bands."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

from aftermath_kv.branding import METHOD_NAME
from aftermath_kv.reporting.plot_results import TASKS
from aftermath_kv.reporting.utils import save_paper_figure, set_style

COLORS = set_style()
STYLES = {
    "baseline": {
        "color": COLORS["palette"][4],
        "marker": "s",
        "label": "Baseline",
        "ls": "--",
    },
    "mlp_qr": {
        "color": COLORS["palette"][1],
        "marker": "^",
        "label": "MLP + QR",
        "ls": "-",
    },
    "direct_qr": {
        "color": "#008B8B",
        "marker": "o",
        "label": "DirectQR",
        "ls": "-",
    },
    "eigen": {
        "color": "#555555",
        "marker": "*",
        "label": "Eigen",
        "ls": "-",
    },
    "palu": {
        "color": COLORS["palette"][0],
        "marker": "P",
        "label": "PALU",
        "ls": "-",
    },
    "palu_decoder_refined": {
        "color": COLORS["palette"][2],
        "marker": "D",
        "label": METHOD_NAME,
        "ls": "-",
    },
    "palu_plus_plus": {"color": COLORS["palette"][2], "marker": "D", "label": METHOD_NAME, "ls": "-"},
    "aftermath": {"color": COLORS["palette"][2], "marker": "D", "label": METHOD_NAME, "ls": "-"},
    "palu_decoder_refined_tuned": {
        "color": "#008B8B", "marker": "o", "label": f"{METHOD_NAME} (tuned)", "ls": "--",
    },
    "matryoshka_kv": {"color": COLORS["palette"][3], "marker": "X", "label": "MatryoshkaKV", "ls": "-"},
    "recalkv": {"color": COLORS["palette"][5], "marker": "v", "label": "ReCalKV", "ls": "-"},
}
METHOD_ORDER = (
    "eigen",
    "mlp_qr",
    "direct_qr",
    "matryoshka_kv",
    "recalkv",
    "palu",
    "palu_decoder_refined",
    "palu_plus_plus",
    "aftermath",
    "palu_decoder_refined_tuned",
)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "method",
        "seed",
        "requested_ratio",
        "achieved_ratio",
        "wikitext2",
        "c4",
        "hellaswag",
        "mmlu",
    }
    missing = required.difference(rows[0] if rows else ())
    if missing:
        raise ValueError(f"Overview CSV is empty or missing columns: {sorted(missing)}")
    return rows


def summarize(
    rows: list[dict[str, str]], task: str
) -> tuple[dict[str, list[tuple[float, float, float]]], float | None]:
    grouped: dict[tuple[str, float], list[tuple[float, float]]] = defaultdict(list)
    baselines = []
    for row in rows:
        method = row["method"]
        value = float(row[task])
        if method == "baseline":
            baselines.append(value)
            continue
        ratio = float(row["requested_ratio"])
        grouped[(method, ratio)].append((float(row["achieved_ratio"]), value))

    summaries: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for (method, _ratio), values in grouped.items():
        measurements = [value for _, value in values]
        summaries[method].append(
            (
                100 * mean(achieved for achieved, _ in values),
                mean(measurements),
                stdev(measurements) if len(measurements) > 1 else 0.0,
            )
        )
    for points in summaries.values():
        points.sort()
    return dict(summaries), mean(baselines) if baselines else None


def _format_axis(ax, title: str, *, ylabel: str | None) -> None:
    ax.set_xlabel("KV Cache (%)", fontsize=13, labelpad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(45, 105)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.2, axis="y", linestyle="-", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1)
    ax.spines["bottom"].set_linewidth(1)


def plot_group(
    rows: list[dict[str, str]],
    tasks: tuple[str, ...],
    output_dir: Path,
    filename: str,
    *,
    accuracy: bool,
) -> None:
    fig, axes = plt.subplots(1, len(tasks), figsize=(8, 3.5), squeeze=False)
    for index, task in enumerate(tasks):
        ax = axes.flat[index]
        summaries, baseline = summarize(rows, task)
        scale = 100.0 if accuracy else 1.0
        if baseline is not None:
            style = STYLES["baseline"]
            baseline *= scale
            ax.axhline(
                baseline,
                color=style["color"],
                ls=style["ls"],
                lw=2,
                label=style["label"],
                alpha=0.8,
            )
            ax.scatter(
                [100], [baseline], color=style["color"], marker=style["marker"],
                s=30, zorder=5, alpha=0.9,
            )

        for method in METHOD_ORDER:
            points = summaries.get(method, ())
            if not points:
                continue
            style = STYLES[method]
            x = [point[0] for point in points]
            y = [scale * point[1] for point in points]
            sigma = [scale * point[2] for point in points]
            lower = [value - error for value, error in zip(y, sigma, strict=True)]
            upper = [value + error for value, error in zip(y, sigma, strict=True)]
            ax.fill_between(x, lower, upper, color=style["color"], alpha=0.14, linewidth=0)
            ax.plot(
                x, y, color=style["color"], ls=style["ls"], lw=2,
                label=style["label"], marker=style["marker"], markersize=5,
                alpha=0.9,
            )

        _format_axis(
            ax,
            TASKS.get(task, (task,))[0],
            ylabel=("Accuracy (%)" if accuracy else "Perplexity (↓)") if index == 0 else None,
        )
        if index == 0:
            ax.legend(
                fontsize=8,
                loc="lower right" if accuracy else "upper right",
                frameon=False,
            )

    fig.tight_layout()
    save_paper_figure(fig, output_dir / f"{filename}.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", required=True, nargs="+", type=Path,
        help="One or more method_overview.csv files to combine",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("images/method_overview"))
    parser.add_argument("--methods", nargs="+", choices=tuple(STYLES), help="Explicit subset; no model-specific hidden filtering")
    args = parser.parse_args()
    rows = [row for path in args.input for row in load_rows(path)]
    if args.methods:
        rows = [row for row in rows if row["method"] in args.methods]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_group(rows, ("hellaswag", "mmlu"), args.output_dir, "accuracy_tasks", accuracy=True)
    plot_group(rows, ("wikitext2", "c4"), args.output_dir, "perplexity_tasks", accuracy=False)
    print(f"Plots saved to {args.output_dir}/ (mean with ±1 standard deviation)")


if __name__ == "__main__":
    main()
