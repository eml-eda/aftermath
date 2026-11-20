#!/usr/bin/env python3
"""Tables, paired-example intervals, and plots for cache composition studies."""

from __future__ import annotations

import argparse
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    if fields:
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def paired_interval(left, right, *, seed=1, samples=2000):
    """Mean paired-example difference, not a training-seed confidence interval."""
    if len(left) != len(right) or not len(left):
        raise ValueError("Paired examples must be non-empty and aligned")
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    generator = np.random.default_rng(seed)
    bootstraps = [float(delta[generator.integers(len(delta), size=len(delta))].mean())
                  for _ in range(samples)]
    return {"mean_difference": float(delta.mean()),
            "ci95_low": float(np.quantile(bootstraps, 0.025)),
            "ci95_high": float(np.quantile(bootstraps, 0.975)), "paired_examples": len(delta)}


def selected_mask(audit):
    raw = base64.b64decode(audit["selected_mask_base64"])
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: audit["prompt_tokens"]].astype(bool)


def collect(root):
    quantization, longbench, samples = [], [], {}
    for method in ("palu_plus_plus", "recalkv"):
        for path in sorted((root / method / "tasks").glob("*/result.json")):
            result = json.loads(path.read_text())
            spec = result.get("spec", {})
            label = "baseline" if spec.get("native") else method
            row = {"method": label, **spec}
            if spec.get("kind") == "ppl":
                row.update({key: value for key, value in result.items()
                            if key != "spec" and not isinstance(value, dict | list)})
                quantization.append(row)
            elif spec.get("kind") == "longbench":
                key = (label, spec.get("mode", "none"), spec.get("budget", 1.0),
                       spec.get("matched_tokens", False), spec["task"])
                records = [json.loads(file.read_text()) for file in sorted((path.parent / "samples").glob("*.json"))]
                if not records:
                    continue
                samples[key] = records
                row.update({f"metric_{name}": value for name, value in result["metrics"].items()})
                row["examples"] = len(records)
                row["mean_elapsed_seconds"] = np.mean([r["elapsed_seconds"] for r in records])
                row["mean_peak_gpu_bytes"] = np.mean([r["peak_gpu_bytes"] for r in records])
                row["mean_prompt_cache_bytes"] = np.mean([
                    sum(audit["prompt_cache_bytes"] for audit in r["cache_audit"].values()) for r in records
                ])
                row["mean_prompt_cache_ratio"] = np.mean([
                    sum(audit["prompt_cache_bytes"] for audit in r["cache_audit"].values())
                    / r["native_prompt_cache_bytes"] for r in records
                ])
                longbench.append(row)
    return quantization, longbench, samples


def comparisons(samples):
    rows = []
    for key, left in samples.items():
        method, mode, budget, matched, task = key
        candidates = [(method, "none", 1.0, False, task)]
        if method != "baseline":
            candidates.append(("baseline", "none", 1.0, False, task))
        if method == "palu_plus_plus":
            candidates.append(("recalkv", mode, budget, matched, task))
        if mode == "tiered":
            candidates.extend([("baseline", "evict", budget, False, task),
                               (method, "evict", budget, False, task)])
        for other in candidates:
            if other == key or other not in samples:
                continue
            right = samples[other]
            if [r["index"] for r in left] != [r["index"] for r in right]:
                raise ValueError("Example IDs differ between comparisons")
            for metric in left[0]["metrics"]:
                a = [row["metrics"][metric] for row in left]
                b = [row["metrics"].get(metric) for row in right]
                if not all(isinstance(x, int | float) for x in a + b):
                    continue
                rows.append({"method": method, "mode": mode, "budget": budget,
                             "matched_tokens": matched, "task": task, "metric": metric,
                             "reference_method": other[0], "reference_mode": other[1],
                             **paired_interval(a, b)})
    return rows


def selection_overlap(samples):
    rows = []
    for key, left in samples.items():
        method, mode, budget, matched, task = key
        other = ("recalkv", mode, budget, matched, task)
        if method != "palu_plus_plus" or mode == "none" or other not in samples:
            continue
        right = samples[other]
        for a, b in zip(left, right, strict=True):
            for layer in a["cache_audit"]:
                first = selected_mask(a["cache_audit"][layer])
                second = selected_mask(b["cache_audit"][layer])
                rows.append({"task": task, "mode": mode, "budget": budget, "matched_tokens": matched,
                             "example": a["index"], "layer": layer,
                             "jaccard": float((first & second).sum() / max(1, (first | second).sum()))})
    return rows


def report(root, *, plots=True):
    quantization, longbench, samples = collect(root)
    output = root / "reports"
    output.mkdir(parents=True, exist_ok=True)
    for row in quantization:
        reference = next((other for other in quantization if other["method"] == row["method"]
                          and other.get("ratio") == row.get("ratio") and other["dataset"] == row["dataset"]
                          and other["bits"] == 16), None)
        if reference:
            row["ppl_change_vs_unquantized_pct"] = 100 * (row["perplexity"] / reference["perplexity"] - 1)
    write_csv(output / "aftermath_kv.cache.csv", quantization)
    write_csv(output / "longbench.csv", longbench)
    write_csv(output / "paired_differences.csv", comparisons(samples))
    write_csv(output / "selection_overlap.csv", selection_overlap(samples))
    # Macro means are descriptive official-score means, not seed uncertainty.
    grouped = defaultdict(list)
    for row in longbench:
        primary = next((row[name] for name in ("metric_score", "metric_qa_f1_score", "metric_rouge_score") if name in row), None)
        if primary is not None:
            grouped[(row["method"], row["mode"], row.get("budget", 1), row.get("matched_tokens", False))].append(primary)
    write_csv(output / "longbench_macro.csv", [{"method": key[0], "mode": key[1], "budget": key[2],
                                              "matched_tokens": key[3], "tasks_complete": len(values),
                                              "macro_score": float(np.mean(values))}
                                             for key, values in grouped.items()])
    (output / "README.md").write_text(
        "# Cache composition study\n\nOne calibration/training seed. Paired 95% intervals resample evaluation "
        "examples only; they do not measure seed variance. LongBench metrics retain their official "
        "raw units. Incomplete macro averages must not be compared as complete benchmark results.\n\n"
        "Quantization PPL uses numerical quantize/dequantize simulation. The short cached probe uses "
        "real packed bytes and includes FP32 scale/zero metadata and positions. No kernel speedup is claimed.\n"
    )
    if plots and quantization:
        import matplotlib.pyplot as plt

        from aftermath_kv.reporting.plot_method_overview import STYLES

        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        for axis, dataset in zip(axes, ("wikitext2", "c4"), strict=True):
            for method in ("palu_plus_plus", "recalkv"):
                for bits in (3, 4, 16):
                    selected = sorted([row for row in quantization if row["method"] == method
                                       and row["bits"] == bits and row["dataset"] == dataset],
                                      key=lambda r: r["effective_cache_ratio"])
                    if selected:
                        axis.plot([100 * r["effective_cache_ratio"] for r in selected],
                                  [r["perplexity"] for r in selected], color=STYLES[method]["color"],
                                  marker=STYLES[method]["marker"],
                                  linestyle={3: ":", 4: "--", 16: "-"}[bits],
                                  label=f"{STYLES[method]['label']} {bits}-bit")
            baseline = next((r for r in quantization if r["method"] == "baseline" and r["dataset"] == dataset), None)
            if baseline:
                axis.axhline(baseline["perplexity"], color="gray", linestyle="--", label="Baseline")
            axis.set(xlabel="Persistent KV cache incl. metadata (%)", ylabel="Perplexity", title=dataset)
            axis.grid(alpha=0.2)
        for axis in axes:
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output / "aftermath_kv.cache.png", dpi=200)
        figure.savefig(output / "aftermath_kv.cache.pdf")
        plt.close(figure)
    if plots and longbench:
        import matplotlib.pyplot as plt

        from aftermath_kv.reporting.plot_method_overview import STYLES

        tasks = sorted({row["task"] for row in longbench})
        figure, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 4), squeeze=False)
        for axis, task in zip(axes[0], tasks, strict=True):
            for method in ("baseline", "palu_plus_plus", "recalkv"):
                for mode in ("none", "evict", "tiered"):
                    selected = [row for row in longbench if row["method"] == method
                                and row["task"] == task and row["mode"] == mode
                                and not row.get("matched_tokens", False)]
                    selected.sort(key=lambda row: row["mean_prompt_cache_ratio"])
                    metric = "metric_score"
                    if selected and metric not in selected[0]:
                        metric = next(key for key in selected[0] if key.startswith("metric_"))
                    if selected:
                        axis.plot([100 * row["mean_prompt_cache_ratio"] for row in selected],
                                  [row[metric] for row in selected], color=STYLES[method]["color"],
                                  marker=STYLES[method]["marker"],
                                  linestyle={"none": ":", "evict": "--", "tiered": "-"}[mode],
                                  label=f"{STYLES[method]['label']} {mode}")
            axis.set(xlabel="Prompt cache incl. metadata (%)", ylabel="Official score",
                     title=task.removeprefix("longbench_"))
            axis.grid(alpha=0.2)
        axes[0, -1].legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(output / "token_selection.png", dpi=200)
        figure.savefig(output / "token_selection.pdf")
        plt.close(figure)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(report(args.root))
