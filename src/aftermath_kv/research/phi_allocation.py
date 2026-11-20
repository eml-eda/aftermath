"""Fixed-budget allocation controls for Phi; no benchmark-driven rank search."""

from __future__ import annotations

import copy
import math

ALLOCATIONS = ("fisher", "uniform", "early_k")


def cache_dimensions(payload: dict) -> int:
    return sum(sum(layer[kind]) for layer in payload["layers"] for kind in ("k", "v"))


def validate_allocation(payload: dict, *, group_dim: int = 640, groups: int = 2) -> None:
    block = payload["rank_block_size"]
    if group_dim % block:
        raise ValueError("Rank block must divide the per-group feature dimension")
    if not payload["layers"]:
        raise ValueError("An allocation requires layers")
    for layer in payload["layers"]:
        for kind in ("k", "v"):
            ranks = layer[kind]
            if (len(ranks) != groups or len(set(ranks)) != 1
                    or any(not isinstance(rank, int) or not 0 < rank <= group_dim or rank % block
                           for rank in ranks)):
                raise ValueError("Expected block-aligned, bounded, equal ranks within each layer/pathway")
    actual = cache_dimensions(payload) / (len(payload["layers"]) * 2 * groups * group_dim)
    if not math.isclose(actual, payload["actual_ratio"], abs_tol=1e-12):
        raise ValueError("Recorded cache ratio disagrees with tensor dimensions")


def allocation_profile(source: dict, allocation: str, *, group_dim: int = 640, groups: int = 2) -> dict:
    """Protect the first quarter's K ranks, paying from later ranks exactly.

    The early K floor is the uniform rank at this budget. Keep early V intact.
    Later K/V donate blocks in proportion to their capacity above one block,
    with largest-remainder rounding. No measured task errors enter this rule.
    """
    if allocation not in ALLOCATIONS:
        raise ValueError(f"Unknown allocation {allocation!r}")
    validate_allocation(source, group_dim=group_dim, groups=groups)
    result = copy.deepcopy(source)
    layers, block = result["layers"], result["rank_block_size"]
    budget = cache_dimensions(source)
    # A layer/pathway has the same rank in each group; count one group's blocks.
    target_units, remainder = divmod(budget, groups * block)
    if remainder:
        raise ValueError("Budget is not representable by the runtime's shared group ranks")
    uniform_units, remainder = divmod(target_units, len(layers) * 2)
    if remainder and allocation == "uniform":
        raise ValueError("This budget cannot be represented by exactly uniform ranks")
    protected_layers = max(1, len(layers) // 4)
    raised = 0
    if allocation == "uniform":
        for layer in layers:
            for kind in ("k", "v"):
                layer[kind] = [uniform_units * block] * groups
    elif allocation == "early_k":
        for layer in layers[:protected_layers]:
            original = layer["k"][0] // block
            updated = max(original, uniform_units)
            raised += updated - original
            layer["k"] = [updated * block] * groups
        donors = [(index, kind) for index in range(protected_layers, len(layers)) for kind in ("k", "v")]
        capacities = [layers[index][kind][0] // block - 1 for index, kind in donors]
        total = sum(capacities)
        if raised > total:
            raise ValueError("Insufficient later-layer capacity to protect early keys")
        if raised:
            removals = [raised * capacity // total for capacity in capacities]
            leftover = raised - sum(removals)
            order = sorted(range(len(donors)), key=lambda j: (-(raised * capacities[j] % total), j))
            for j in order[:leftover]:
                removals[j] += 1
            for (index, kind), removed in zip(donors, removals, strict=True):
                rank = layers[index][kind][0] - removed * block
                layers[index][kind] = [rank] * groups
    result["search"] = f"phi_allocation_{allocation}"
    result["allocation_audit"] = {
        "allocation": allocation, "cache_dimensions": budget,
        "protected_layers": protected_layers if allocation == "early_k" else 0,
        "early_k_floor": uniform_units * block if allocation == "early_k" else None,
        "reallocated_dimensions": raised * groups * block,
        "uses_benchmark_labels": False,
    }
    validate_allocation(result, group_dim=group_dim, groups=groups)
    if cache_dimensions(result) != budget:
        raise AssertionError("Allocation changed the cache budget")
    return result
