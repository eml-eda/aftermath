"""Compare fixed-surface global rank allocators from a grid-search summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aftermath_kv.decomposition.allocation import (
    AllocationUnit,
    RankCandidate,
    coordinate_refine,
    lagrangian_allocation,
    multiple_choice_knapsack,
)


def load_units(path: Path) -> tuple[list[AllocationUnit], int]:
    payload = json.loads(path.read_text())
    layers = payload.get("layers", {})
    if not layers:
        raise ValueError(f"No error surfaces in {path}")
    first = next(iter(layers.values()))
    matrix = first["errors_matrix"]
    rank_k = sorted(
        {
            int(layer.get("best_rank_k", 0))
            for layer in layers.values()
            if int(layer.get("best_rank_k", 0)) > 0
        },
        reverse=True,
    )
    rank_v = sorted(
        {
            int(layer.get("best_rank_v", 0))
            for layer in layers.values()
            if int(layer.get("best_rank_v", 0)) > 0
        }
    )
    # Comprehensive summaries from older runs omit the candidate lists.  Infer
    # their lengths only when every row/column best rank is recoverable; newer
    # campaign summaries include them explicitly.
    rank_k = [int(value) for value in payload.get("rank_k_list", rank_k)]
    rank_v = [int(value) for value in payload.get("rank_v_list", rank_v)]
    if len(rank_k) != len(matrix) or len(rank_v) != len(matrix[0]):
        raise ValueError("Grid summary must include rank_k_list and rank_v_list")
    units = []
    for layer_key, layer in sorted(layers.items(), key=lambda item: int(item[0])):
        candidates = []
        for key_index, key_rank in enumerate(sorted(rank_k, reverse=True)):
            for value_index, value_rank in enumerate(sorted(rank_v)):
                error = layer["errors_matrix"][key_index][value_index]
                if error is not None:
                    candidates.append(
                        RankCandidate(
                            rank=key_rank * 100000 + value_rank,
                            cost=key_rank + value_rank,
                            error=float(error),
                        )
                    )
        units.append(AllocationUnit(int(layer_key), "kv", 0, tuple(candidates)))
    full_rank = max(max(rank_k), max(rank_v))
    return units, full_rank


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--target-ratio", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    units, full_rank = load_units(args.summary)
    budget = round(args.target_ratio * len(units) * 2 * full_rank)
    dynamic = multiple_choice_knapsack(units, budget)
    lagrangian = lagrangian_allocation(units, budget)
    refined = coordinate_refine(units, budget, dynamic, max_rounds=3)

    def serialize(result):
        return {
            "method": result.method,
            "total_cost": result.total_cost,
            "total_error": result.total_error,
            "iterations": result.iterations,
            "rank_config": [
                [candidate.rank // 100000, candidate.rank % 100000]
                for _, candidate in sorted(result.choices.items())
            ],
        }

    payload = {
        "schema_version": 1,
        "source": str(args.summary),
        "target_ratio": args.target_ratio,
        "budget": budget,
        "multiple_choice_knapsack": serialize(dynamic),
        "lagrangian": serialize(lagrangian),
        "coordinate_refine": serialize(refined),
        "warning": "Fixed surfaces do not model compressed-prefix interactions.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
