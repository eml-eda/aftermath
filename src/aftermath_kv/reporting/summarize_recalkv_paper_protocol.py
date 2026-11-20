"""Aggregate independent rounds without modifying raw provenance/results."""

import argparse
import csv
import json
import statistics
from pathlib import Path


def summarize(report: dict) -> list[dict]:
    if report["status"] != "succeeded":
        raise ValueError("Protocol run has not succeeded")
    summary = []
    for length in report["lengths"]:
        for policy in ["fixed", "growing"]:
            for timer in ["per_call", "whole_loop"]:
                selected = [row for row in report["rows"] if row["nominal_prefix"] == length
                            and row["cache_policy"] == policy and row["timer"] == timer]
                paths = {}
                for path in ["native_eager", "compressed"]:
                    rows = [row for row in selected if row["pathway"] == path]
                    if (len(rows) != report["rounds"] or
                            {row["round"] for row in rows} != set(range(report["rounds"]))):
                        raise ValueError("Incomplete or duplicate protocol rounds")
                    paths[path] = [row["mean_ms"] for row in rows]
                native, compressed = paths["native_eager"], paths["compressed"]
                summary.append({
                    "nominal_prefix": length, "cache_policy": policy, "timer": timer,
                    "retained_ratio": report["retained_ratio"],
                    "native_mean_ms": statistics.mean(native),
                    "compressed_mean_ms": statistics.mean(compressed),
                    "native_round_std_ms": statistics.stdev(native) if len(native) > 1 else 0,
                    "compressed_round_std_ms": statistics.stdev(compressed) if len(compressed) > 1 else 0,
                    "speedup": statistics.mean(native) / statistics.mean(compressed),
                })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(json.loads((args.root / "results.json").read_text()))
    with (args.root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
