from __future__ import annotations

import pytest

from aftermath_kv.decomposition.allocation import (
    AllocationUnit,
    RankCandidate,
    allocation_cache_ratio,
    coordinate_refine,
    lagrangian_allocation,
    multiple_choice_knapsack,
)


def _units():
    return (
        AllocationUnit(
            0,
            "k",
            0,
            (RankCandidate(2, 2, 0.5), RankCandidate(4, 4, 0.1)),
        ),
        AllocationUnit(
            0,
            "v",
            0,
            (RankCandidate(2, 2, 0.6), RankCandidate(4, 4, 0.05)),
        ),
    )


def test_multiple_choice_knapsack_obeys_budget_and_finds_optimum():
    result = multiple_choice_knapsack(_units(), budget=6)

    assert result.total_cost == 6
    assert result.total_error == pytest.approx(0.55)
    assert sum(choice.rank for choice in result.choices.values()) == 6
    assert allocation_cache_ratio(result, full_cost=8) == pytest.approx(0.75)


def test_lagrangian_and_coordinate_allocations_remain_feasible():
    units = _units()
    lagrangian = lagrangian_allocation(units, budget=6)
    refined = coordinate_refine(units, 6, lagrangian, max_rounds=2)

    assert lagrangian.total_cost <= 6
    assert refined.total_cost <= 6
    assert refined.total_error <= lagrangian.total_error


def test_allocation_rejects_infeasible_budget():
    with pytest.raises(ValueError, match="minimum feasible"):
        multiple_choice_knapsack(_units(), budget=3)
