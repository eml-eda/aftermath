"""Three-panel decoder-objective diagnostics from saved, complete measurements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from aftermath_kv.reporting.plot_method_overview import STYLES
from aftermath_kv.reporting.utils import prepare_paper_figure, save_paper_figure, set_style

METRICS = (("attention_relative_frobenius", "Attention output", "Relative error ↓"),
           ("decoder_relative_frobenius", "Decoder-layer output", "Relative error ↓"),
           ("decoder_cosine", "Output alignment", "Cosine similarity ↑"))
ORDER = ("palu", "recalkv", "palu_decoder_refined")


def read_results(source: Path) -> tuple[dict, list[dict]]:
    report = json.loads(source.read_text())
    if report["status"] != "succeeded":
        raise ValueError("Do not plot incomplete diagnostics")
    protocol, rows = report["protocol"], report["rows"]
    indexed = {}
    for row in rows:
        key = row["method"], row["layer"]
        if key in indexed or row["method"] not in ORDER:
            raise ValueError("Duplicate layer or unknown method")
        if row["samples"] != protocol["nsamples"] or row["tokens"] != protocol["nsamples"] * protocol["seqlen"]:
            raise ValueError("Not all declared samples were measured")
        for metric, _, _ in METRICS:
            value = row[metric]
            if not math.isfinite(value) or (metric != "decoder_cosine" and value < 0):
                raise ValueError("Invalid layer metric")
        if not -1.000001 <= row["decoder_cosine"] <= 1.000001:
            raise ValueError("Invalid cosine similarity")
        indexed[key] = row
    methods = {row["method"] for row in rows}
    if not {"palu", "palu_decoder_refined"} <= methods:
        raise ValueError("The paired PALU/AfterMath control is required")
    for method in methods:
        if {row["layer"] for row in rows if row["method"] == method} != set(range(protocol["num_layers"])):
            raise ValueError("Incomplete layer coverage")
    return protocol, rows


def build(source: Path, output: Path) -> None:
    protocol, rows = read_results(source)
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 1.95), layout="constrained")
    for axis, (metric, title, ylabel) in zip(axes, METRICS, strict=True):
        for method in ORDER:
            selected = sorted((row for row in rows if row["method"] == method), key=lambda row: row["layer"])
            if not selected:
                continue
            style = STYLES[method]
            axis.plot([row["layer"] for row in selected], [row[metric] for row in selected],
                      color=style["color"], marker=style["marker"], label=style["label"],
                      markevery=max(1, protocol["num_layers"] // 8))
        axis.set(title=title, xlabel="Layer", ylabel=ylabel)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.grid(axis="y", alpha=.2)
        if metric == "decoder_cosine":
            axis.axhline(1, color="#777777", lw=.7, ls=":")
        limits = axis.get_ylim()
        baseline = limits[0] if metric == "decoder_cosine" else 0
        for line in axis.lines:
            if line.get_label() not in {style["label"] for style in STYLES.values()}:
                continue
            axis.fill_between(line.get_xdata(), baseline, line.get_ydata(),
                              color=line.get_color(), alpha=.10, linewidth=0, zorder=1)
        axis.set_ylim(limits)
    prepare_paper_figure(fig)
    axes[0].legend(loc="upper left", frameon=False)
    save_paper_figure(fig, output / "layer_preservation.png")
    plt.close(fig)
    with (output / "layer_preservation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {method: {metric: mean(row[metric] for row in rows if row["method"] == method)
                      for metric, _, _ in METRICS} for method in ORDER if any(row["method"] == method for row in rows)}
    changes = {}
    for metric, _, _ in METRICS:
        palu, ours = means["palu"][metric], means["palu_decoder_refined"][metric]
        changes[metric] = (ours - palu if metric == "decoder_cosine" else
                           100 * (ours / palu - 1) if palu else None)
    summary = {"layer_means": means, "ours_minus_palu": changes,
               "error_change_units": "relative percent; negative is lower error",
               "cosine_change_units": "absolute cosine difference, not relative percent",
               "source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "protocol": protocol}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    caption = (f"Layer-level output preservation on {protocol['model']} using all "
               f"{protocol['nsamples']} held-out WikiText-2 validation sequences of length {protocol['seqlen']}. "
               "Each compressed layer receives the same uncompressed-prefix hidden states. "
               "We report relative Frobenius error of the attention output after output projection, "
               "relative Frobenius error of the complete decoder-layer output, and mean token-wise "
               "decoder-output cosine similarity. PALU and our method use identical per-layer ranks and grouping. "
               "Curves are single-seed point estimates, not confidence intervals; overlapping curves indicate unchanged layers. "
               "Light fills extend beneath each curve to zero for errors or to the displayed lower axis limit for cosine; "
               "they are decorative, not uncertainty bands.")
    if "dtype" in protocol:
        caption += f" Runtime dtype: {protocol['dtype']}; norm accumulation uses FP64."
    (output / "caption.txt").write_text(caption + "\n")
    (output / "README.md").write_text(
        "# Layer-output preservation diagnostics\n\n" + caption + "\n\n"
        "These are isolated-layer diagnostics, not compressed-prefix propagation or end-to-end perplexity. "
        "Both native and compressed layers see teacher-prefix inputs; do not describe these curves as cumulative error. "
        "Attention errors are normalized by attention-output norm, and decoder errors by decoder-output norm. "
        "Residuals make these different scales; compare methods within each panel, not panel heights. "
        "No old StiefAttention numbers or percentages were reused. Report cosine changes in absolute units, "
        "not ambiguous percentages. Filled areas beneath curves are decorative, not uncertainty intervals.\n\n"
        "See summary.json for measured layer means and signed PALU-to-Ours changes. "
        "Do not claim improved metrics, deeper-layer patterns, causal error amplification, or proxy-objective "
        "inferiority unless the new measurements actually support them.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.input, args.output)
