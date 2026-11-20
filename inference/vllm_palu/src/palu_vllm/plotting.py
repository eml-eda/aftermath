"""Standalone performance figures; failed cells are never plotted as measurements."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def plot_results(results: Path, output: Path) -> dict:
    import matplotlib.pyplot as plt

    records = [json.loads(p.read_text()) for p in sorted((results / "cells").glob("*/result.json"))]
    records = [r for r in records if r["status"] == "succeeded"]
    if not records:
        raise ValueError("No successful benchmark cells to plot")
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for concurrency in sorted({r["spec"]["concurrency"] for r in records}):
        for metric, ylabel in (
            ("ttft_seconds", "Time to first token (s)"),
            ("tpot_seconds", "Time per output token (s)"),
            ("throughput", "Aggregate output tokens/s"),
        ):
            fig, axis = plt.subplots(figsize=(6.4, 4.0))
            for label in sorted({r["spec"]["label"] for r in records}):
                cells = sorted(
                    (
                        r
                        for r in records
                        if r["spec"]["concurrency"] == concurrency and r["spec"]["label"] == label
                    ),
                    key=lambda r: r["spec"]["prompt_length"],
                )
                if not cells:
                    continue
                samples = [
                    (
                        [x["output_tokens_per_second"] for x in cell["rounds"]]
                        if metric == "throughput"
                        else [
                            float(
                                np.median(
                                    [q[metric] for q in x["requests"] if q[metric] is not None]
                                )
                            )
                            for x in cell["rounds"]
                        ]
                    )
                    for cell in cells
                ]
                means = [np.mean(s) for s in samples]
                std = [np.std(s, ddof=1) if len(s) > 1 else 0.0 for s in samples]
                axis.errorbar(
                    [c["spec"]["prompt_length"] for c in cells],
                    means,
                    yerr=std,
                    marker="o",
                    capsize=3,
                    label=label,
                )
            axis.set(xlabel="Prompt length (tokens)", ylabel=ylabel, xscale="log")
            axis.grid(alpha=0.25)
            axis.legend()
            fig.tight_layout()
            for suffix in ("png", "pdf"):
                path = output / f"{metric}_concurrency_{concurrency}.{suffix}"
                fig.savefig(path, dpi=200)
                paths.append(str(path))
            plt.close(fig)
    return {"figures": paths, "error_bars": "standard deviation across independent timing rounds"}
