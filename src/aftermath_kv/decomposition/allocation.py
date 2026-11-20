"""Global rank allocation over layer/pathway/head-group units."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class RankCandidate:
    rank: int
    cost: int
    error: float
    stability_penalty: float = 0.0

    @property
    def objective(self) -> float:
        return float(self.error + self.stability_penalty)


@dataclass(frozen=True)
class AllocationUnit:
    layer: int
    pathway: str
    head_group: int
    candidates: tuple[RankCandidate, ...]

    @property
    def key(self) -> str:
        return f"layer_{self.layer}:{self.pathway}:group_{self.head_group}"


@dataclass(frozen=True)
class AllocationResult:
    choices: dict[str, RankCandidate]
    total_cost: int
    total_error: float
    method: str
    iterations: int = 1


def _validate(units: Iterable[AllocationUnit], budget: int) -> tuple[AllocationUnit, ...]:
    values = tuple(units)
    if budget < 0:
        raise ValueError("Allocation budget must be non-negative")
    if not values:
        raise ValueError("At least one allocation unit is required")
    for unit in values:
        if not unit.candidates:
            raise ValueError(f"Allocation unit {unit.key} has no candidates")
        if any(candidate.cost < 0 for candidate in unit.candidates):
            raise ValueError(f"Allocation unit {unit.key} has a negative cache cost")
    minimum = sum(min(candidate.cost for candidate in unit.candidates) for unit in values)
    if minimum > budget:
        raise ValueError(f"Budget {budget} is below minimum feasible cache cost {minimum}")
    return values


def _result(
    units: tuple[AllocationUnit, ...],
    selected: tuple[int, ...],
    method: str,
    iterations: int = 1,
) -> AllocationResult:
    choices = {
        unit.key: unit.candidates[index] for unit, index in zip(units, selected, strict=True)
    }
    return AllocationResult(
        choices,
        sum(candidate.cost for candidate in choices.values()),
        sum(candidate.objective for candidate in choices.values()),
        method,
        iterations,
    )


def multiple_choice_knapsack(units: Iterable[AllocationUnit], budget: int) -> AllocationResult:
    """Solve fixed-surface allocation exactly with integer-cost dynamic programming."""
    values = _validate(units, budget)
    states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for unit in values:
        next_states: dict[int, tuple[float, tuple[int, ...]]] = {}
        for used, (objective, selected) in states.items():
            for index, candidate in enumerate(unit.candidates):
                cost = used + candidate.cost
                if cost > budget:
                    continue
                proposed = (objective + candidate.objective, (*selected, index))
                current = next_states.get(cost)
                if current is None or proposed < current:
                    next_states[cost] = proposed
        states = next_states
    if not states:
        raise ValueError("No feasible multiple-choice allocation")
    _, (_, selected) = min(
        states.items(),
        key=lambda item: (item[1][0], item[0], item[1][1]),
    )
    return _result(values, selected, "multiple_choice_knapsack")


def lagrangian_allocation(
    units: Iterable[AllocationUnit],
    budget: int,
    *,
    iterations: int = 60,
) -> AllocationResult:
    """Choose candidates minimizing error + lambda * cache cost."""
    values = _validate(units, budget)

    def choose(lagrange: float) -> tuple[tuple[int, ...], int]:
        selected = tuple(
            min(
                range(len(unit.candidates)),
                key=lambda index: (
                    unit.candidates[index].objective + lagrange * unit.candidates[index].cost,
                    unit.candidates[index].cost,
                    unit.candidates[index].rank,
                ),
            )
            for unit in values
        )
        cost = sum(
            unit.candidates[index].cost for unit, index in zip(values, selected, strict=True)
        )
        return selected, cost

    low, high = 0.0, 1.0
    while choose(high)[1] > budget:
        high *= 2
        if high > 1e12:
            break
    feasible: tuple[int, ...] | None = None
    for _ in range(iterations):
        middle = (low + high) / 2
        selected, cost = choose(middle)
        if cost <= budget:
            feasible = selected
            high = middle
        else:
            low = middle
    if feasible is None:
        feasible = tuple(
            min(
                range(len(unit.candidates)),
                key=lambda index: (unit.candidates[index].cost, unit.candidates[index].objective),
            )
            for unit in values
        )
    return _result(values, feasible, "lagrangian", iterations)


def coordinate_refine(
    units: Iterable[AllocationUnit],
    budget: int,
    initial: AllocationResult,
    *,
    propagated_error: Callable[[dict[str, RankCandidate]], float] | None = None,
    max_rounds: int = 3,
) -> AllocationResult:
    """Perform budget-preserving one-unit changes or two-unit swaps.

    ``propagated_error`` can rebuild a compressed prefix and therefore makes
    this refinement prefix-aware.  Without it, the fixed local objectives are
    used and the result remains explicitly a fixed-surface approximation.
    """
    values = _validate(units, budget)
    indices = []
    for unit in values:
        selected = initial.choices[unit.key]
        indices.append(unit.candidates.index(selected))

    def score(selected_indices: list[int]) -> tuple[float, int]:
        choices = {
            unit.key: unit.candidates[index]
            for unit, index in zip(values, selected_indices, strict=True)
        }
        cost = sum(candidate.cost for candidate in choices.values())
        objective = (
            propagated_error(choices)
            if propagated_error is not None
            else sum(candidate.objective for candidate in choices.values())
        )
        return float(objective), cost

    current_score, _ = score(indices)
    completed_rounds = 0
    for round_index in range(max_rounds):
        best = (current_score, tuple(indices))
        for first, unit in enumerate(values):
            for first_choice in range(len(unit.candidates)):
                proposal = list(indices)
                proposal[first] = first_choice
                objective, cost = score(proposal)
                if cost <= budget and (objective, tuple(proposal)) < best:
                    best = (objective, tuple(proposal))
                for second in range(first + 1, len(values)):
                    for second_choice in range(len(values[second].candidates)):
                        swap = list(proposal)
                        swap[second] = second_choice
                        objective, cost = score(swap)
                        if cost <= budget and (objective, tuple(swap)) < best:
                            best = (objective, tuple(swap))
        if best[0] >= current_score:
            break
        current_score, selected_tuple = best
        indices = list(selected_tuple)
        completed_rounds = round_index + 1
    return _result(values, tuple(indices), "coordinate_refine", completed_rounds)


def allocation_cache_ratio(result: AllocationResult, full_cost: int) -> float:
    if full_cost <= 0:
        raise ValueError("Full cache cost must be positive")
    return result.total_cost / full_cost
