"""Validated numerical attention-latency tables; no figure-generation dependencies."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from aftermath_kv.reporting.paper import _csv

COORDINATES = ("query_heads", "head_dim", "gqa_ratio", "group_size", "requested_ratio", "length", "policy")
def summarize(report: dict) -> list[dict]:
    if report["status"] != "succeeded":
        raise ValueError("Only complete, correctness-gated measurements can be summarized")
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
                            cs = [cells[(ratio, length, policy, layer, round_id, "aftermath_triton")]["mean_ms"]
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

def cell_key(row: dict) -> tuple:
    return tuple(row[key] for key in COORDINATES)

def summarize_shapes(report: dict) -> list[dict]:
    if report["status"] != "succeeded" or not report["speedups_measured_not_extrapolated"]:
        raise ValueError("Only completed measured sweeps may be summarized")
    cells = {cell_key(row): row for row in report["grid"]}
    if len(cells) != len(report["grid"]):
        raise ValueError("Duplicate grid cells")
    checks = {cell_key(row): row for row in report["checks"]}
    if len(checks) != len(report["checks"]) or checks.keys() != cells.keys():
        raise ValueError("Missing or duplicate numerical checks")
    for row in checks.values():
        if not row["finite"] or any(not math.isfinite(row[key]) or row[key] > report["tolerance"]
                                    for key in ("compressed_relative_l2", "sdpa_vs_eager_relative_l2")):
            raise ValueError("Failed correctness gate")
    measured = {}
    for row in report["rows"]:
        key = (*cell_key(row), row["round"], row["backend"])
        if key in measured or not 0 < row["mean_ms"] < float("inf"):
            raise ValueError("Duplicate or invalid timing")
        measured[key] = row["mean_ms"]
    expected = {(*key, round_id, backend) for key in cells
                for round_id in range(report["rounds"])
                for backend in ("hf_eager", "hf_sdpa", "palu_triton")}
    if measured.keys() != expected:
        raise ValueError("Incomplete timing grid")
    summary = []
    for key, cell in cells.items():
        for backend in ("hf_eager", "hf_sdpa"):
            native = [measured[(*key, r, backend)] for r in range(report["rounds"])]
            compressed = [measured[(*key, r, "palu_triton")] for r in range(report["rounds"])]
            ratios = [n / c for n, c in zip(native, compressed, strict=True)]
            summary.append({**cell, "baseline": backend, "native_ms": mean(native),
                            "compressed_ms": mean(compressed), "speedup": mean(native) / mean(compressed),
                            "speedup_round_sd": stdev(ratios) if len(ratios) > 1 else 0.,
                            "rounds": report["rounds"], "evidence": "measured_synthetic_attention",
                            "compressed_relative_l2": checks[key]["compressed_relative_l2"]})
    return summary
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("trained", "shapes"), default="trained")
    args = parser.parse_args()
    if args.kind == "shapes":
        if len(args.source) != 1:
            parser.error("Use one complete --paper-shapes report")
        rows = summarize_shapes(json.loads(args.source[0].read_text()))
    else:
        rows = summarize(merge_reports(args.source))
    args.output.mkdir(parents=True, exist_ok=True)
    _csv(args.output / "latency.csv", rows, list(rows[0]))
    (args.output / "sources.json").write_text(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                                        for p in args.source}, indent=2) + "\n")

if __name__ == "__main__":
    main()
