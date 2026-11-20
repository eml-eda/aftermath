"""Plot RULER context-length degradation from campaign summary CSV."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def plot_ruler(input_path: str | Path, output_path: str | Path) -> None:
    import matplotlib.pyplot as plt

    from aftermath_kv.reporting.plot_method_overview import STYLES

    grouped = defaultdict(list)
    with Path(input_path).open() as handle:
        for row in csv.DictReader(handle):
            grouped[(row["method"], row["ratio"])].append(
                (int(row["length"]), 100 * float(row["macro_score"]))
            )
    fig, axis = plt.subplots(figsize=(8, 5))
    for (method, ratio), values in sorted(grouped.items()):
        values.sort()
        style = STYLES.get(method, {"label": method, "marker": "o", "ls": "-"})
        label = style["label"] if method == "baseline" else f"{style['label']} ({float(ratio):.1f})"
        axis.plot([x / 1024 for x, _ in values], [y for _, y in values],
                  marker=style["marker"], linestyle=style["ls"], color=style.get("color"), label=label)
    axis.set(xlabel="Context length (K tokens)", ylabel="RULER macro score (%)")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plot_ruler(args.input, args.output)


if __name__ == "__main__":
    main()
