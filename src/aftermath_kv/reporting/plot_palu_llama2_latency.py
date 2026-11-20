"""Plot measured attention-module speedups, separating cache-management policies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aftermath_kv.reporting.utils import save_paper_figure, set_style


def summarize(report: dict) -> list[dict]:
    if report["status"] != "succeeded":
        raise ValueError("Only complete, correctness-gated measurements can be plotted")
    cells = {}
    for row in report["rows"]:
        key = (row["ratio"], row["length"], row["policy"], row["layer"], row["round"], row["backend"])
        if key in cells:
            raise ValueError(f"Duplicate measurement: {key}")
        if not row["finite"] or not 0 < row["mean_ms"] < float("inf"):
            raise ValueError(f"Invalid measurement: {key}")
        cells[key] = row
    rows = []
    for ratio in report["ratios"]:
        for length in report["lengths"]:
            for policy in ("fixed", "growing"):
                for baseline in ("hf_eager", "hf_sdpa"):
                    native, compressed, speedups = [], [], []
                    for round_id in range(report["rounds"]):
                        try:
                            ns = [cells[(ratio, length, policy, layer, round_id, baseline)]["mean_ms"]
                                  for layer in report["layers"]]
                            cs = [cells[(ratio, length, policy, layer, round_id, "palu_plus_plus_triton")]["mean_ms"]
                                  for layer in report["layers"]]
                        except KeyError as exc:
                            raise ValueError(f"Incomplete layer/round grid: {exc}") from exc
                        native.append(mean(ns))
                        compressed.append(mean(cs))
                        speedups.append(native[-1] / compressed[-1])
                    rows.append({"retained_ratio": ratio, "prefix_length": length,
                                 "cache_policy": policy, "baseline": baseline,
                                 "layers_measured": len(report["layers"]), "rounds": report["rounds"],
                                 "native_attention_ms": mean(native), "compressed_attention_ms": mean(compressed),
                                 "speedup": mean(native) / mean(compressed),
                                 "speedup_round_sd": stdev(speedups) if len(speedups) > 1 else 0.})
    return rows


def merge_reports(paths: list[Path], *, require_complete_grid: bool = True) -> dict:
    """Combine disjoint ratio/length cells only under matching protocols."""
    reports = [json.loads(path.read_text()) for path in paths]
    for report in reports:
        summarize(report)  # Validate each complete grid before combining it.
    combined = dict(reports[0])
    combined["rows"] = list(combined["rows"])
    combined["ratios"] = list(combined["ratios"])
    combined["lengths"] = list(combined["lengths"])
    covered = {(ratio, length) for ratio in combined["ratios"] for length in combined["lengths"]}
    for report in reports[1:]:
        for key in ("model", "revision", "layers", "rounds", "warmups", "repeats",
                    "dtype", "seed", "protocol", "kernel"):
            if report.get(key) != combined.get(key):
                raise ValueError(f"Cannot merge different latency protocols: {key}")
        for key in ("torch", "triton", "transformers", "device", "cuda", "harness_sha256"):
            if report["environment"].get(key) != combined["environment"].get(key):
                raise ValueError(f"Cannot merge different environments: {key}")
        incoming = {(ratio, length) for ratio in report["ratios"] for length in report["lengths"]}
        if incoming & covered:
            raise ValueError("Cannot merge overlapping ratio/length sweeps")
        covered.update(incoming)
        combined["ratios"] = list(set(combined["ratios"]) | set(report["ratios"]))
        combined["lengths"] = list(set(combined["lengths"]) | set(report["lengths"]))
        combined["rows"].extend(report["rows"])
    combined["ratios"].sort(reverse=True)
    combined["lengths"].sort()
    identities = {}
    for row in combined["rows"]:
        identity = tuple(row.get(key) for key in ("rank_k", "rank_v", "actual_model_ratio", "weight_sha256"))
        key = (row["ratio"], row["layer"])
        if key in identities and identities[key] != identity:
            raise ValueError("Cannot merge different checkpoint weights/ranks at the same ratio/layer")
        identities[key] = identity
    if require_complete_grid:
        summarize(combined)  # By default require a complete rectangular union.
    return combined


def plot_latency(report: dict, rows: list[dict], output: Path, baseline: str,
                 policies: tuple[str, ...], *, kind: str = "line", show_titles: bool = True) -> None:
    """Keep cache-policy selection explicit when rendering main/control figures."""
    if kind not in {"line", "bar"}:
        raise ValueError("Expected line or bar latency figure")
    colors = ["#9063B5", "#E69F00", "#4C8DAD", "#59A14F", "#D65F5F"]
    hatches = ("/", "\\", "//", "-", "+")
    retained = sorted(100 * ratio for ratio in report["ratios"])
    spacing = min((b - a for a, b in zip(retained[:-1], retained[1:], strict=True)), default=10)
    width = .8 * spacing / len(report["lengths"])
    fig, axes = plt.subplots(1, len(policies), figsize=(4.7 * len(policies), 2.25 if kind == "bar" else 3.5),
                             squeeze=False, constrained_layout=True)
    for axis, policy in zip(axes[0], policies, strict=True):
        axis.axhline(1, color="gray", ls="--", lw=1)
        for i, length in enumerate(sorted(report["lengths"])):
            length_label = str(length) if length < 1024 else f"{length / 1024:g}K"
            points = sorted((row for row in rows if row["baseline"] == baseline
                             and row["cache_policy"] == policy and row["prefix_length"] == length),
                            key=lambda row: row["retained_ratio"])
            x = [100 * row["retained_ratio"] for row in points]
            y = [row["speedup"] for row in points]
            sd = [row["speedup_round_sd"] for row in points]
            if kind == "bar":
                offset = (i - (len(report["lengths"]) - 1) / 2) * width
                bars = axis.bar([value + offset for value in x], y, width=width, yerr=sd,
                         color=colors[i % len(colors)], capsize=2,
                         hatch=hatches[i % len(hatches)], edgecolor="#404040", linewidth=.45,
                         label=length_label, error_kw={"elinewidth": 1})
                for bar, speedup in zip(bars, y, strict=True):
                    bar.set_hatch_linewidth(.9 if length == 16384 else .5)
                    # Highlight measured acceleration, not statistical significance.
                    bar.set_linewidth(1.35 if speedup > 1 else .45)
            else:
                axis.errorbar(x, y, yerr=sd, color=colors[i % len(colors)],
                              marker="o", capsize=3, label=length_label)
        axis.set_xticks(retained, [f"{value:.0f}%" for value in retained])
        title = "Growing cache (includes cache copying)" if policy == "growing" else "Preallocated cache"
        axis.set(title=title if show_titles else "", xlabel="Retained KV cache (%)", ylabel="Speedup (×)")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_fontsize(10)
    axes[0, -1].legend(title="Prompt length", fontsize=8, title_fontsize=8)
    if show_titles:
        fig.suptitle(f"Llama-2-7B AfterMath vs HF {'eager' if baseline == 'hf_eager' else 'SDPA'}", fontsize=12)
    save_paper_figure(fig, output)
    plt.close(fig)


def build(source: Path, output: Path, additional_sources: list[Path] | None = None,
          lengths: list[int] | None = None, excluded_ratios: tuple[float, ...] = (.9,)) -> None:
    sources = [source, *(additional_sources or [])]
    # Extensions can cover different ratios/lengths. Validate every source and
    # its provenance first, then require completeness of the displayed grid.
    report = merge_reports(sources, require_complete_grid=False)
    ratios = [ratio for ratio in report["ratios"] if ratio not in excluded_ratios]
    if not ratios:
        raise ValueError("Retained-ratio exclusion leaves no measured data")
    report = {**report, "ratios": ratios,
              "rows": [row for row in report["rows"] if row["ratio"] in ratios]}
    if lengths is not None:
        if not lengths or len(set(lengths)) != len(lengths) or not set(lengths) <= set(report["lengths"]):
            raise ValueError("Select unique, measured prefix lengths")
        report = {**report, "lengths": sorted(lengths),
                  "rows": [row for row in report["rows"] if row["length"] in lengths]}
    rows = summarize(report)
    output.mkdir(parents=True, exist_ok=True)
    controls = output / "controls"
    controls.mkdir(exist_ok=True)
    for path, selected in ((output / "summary.csv", [row for row in rows if row["cache_policy"] == "growing"]),
                           (controls / "summary.csv", rows)):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    set_style()
    for baseline in ("hf_eager", "hf_sdpa"):
        filename = f"llama2_7b_palu_plus_plus_{baseline}.png"
        plot_latency(report, rows, output / filename, baseline, ("growing",), kind="bar", show_titles=False)
        plot_latency(report, rows, controls / filename, baseline, ("growing", "fixed"))
    (output / "README.md").write_text(
        "# Llama-2-7B AfterMath attention latency\n\n"
        "Main figures and summary.csv show growing-cache results only. "
        "Main figures use compact grouped bars with context-specific hatch patterns; "
        "thicker contours mark point-estimate speedups above 1×, not statistical significance. "
        "The controls retain the two-policy line aftermath_kv.reporting. "
        "Main figures omit titles and subtitles; their baseline is identified by the filename. "
        "The x-axis is retained KV cache (%); colors identify prompt lengths. "
        "The two-policy figures and complete summary are preserved in controls/; raw measurements are unchanged.\n\n"
        "Real trained checkpoint factors; batch-1, one-token decoding. Native baselines are actual HF attention modules. "
        "Prefix preparation, decoder MLP, sampling, and scheduling are excluded. "
        "Speedup is mean native attention-module latency divided by mean compressed latency, "
        "averaging all selected layers equally; it is not full-model tokens/s. "
        "Error bars are between-round SD of paired speedups, not calibration-seed uncertainty.\n\n"
        f"Layers measured: {report['layers']}. Warmups: {report['warmups']}; timed calls: {report['repeats']}; rounds: {report['rounds']}.\n\n"
        f"Displayed prefix lengths: {report['lengths']}. Other measured lengths remain in the raw source files.\n\n"
        f"Displayed retained ratios: {report['ratios']}; excluded ratios: {list(excluded_ratios)}. Raw measurements are preserved.\n\n"
        "Growing-cache runs include concatenation/copying and fix query position as in the public author procedure. "
        "They are synthetic timing tests, not valid generation trajectories. Fixed-cache runs overwrite one reserved decode slot. "
        "Prefixes beyond 4K exceed the model's native context and measure operator scaling only. "
        "No monotonic acceleration trend is assumed. Sources:\n\n" +
        "".join(f"- {path.absolute()} (SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()})\n"
                for path in sources)
    )
    print(f"Saved latency figures and summary to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--additional-source", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 65536],
                        help="Measured prefixes to display (default: 4K, 16K, 64K)")
    parser.add_argument("--exclude-retained-ratios", type=float, nargs="*", default=[.9],
                        help="Hide specified retained ratios (default: 0.9); pass without values to show all")
    args = parser.parse_args()
    build(args.source, args.output, args.additional_source, args.lengths, tuple(args.exclude_retained_ratios))
