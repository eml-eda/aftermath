"""Capability-based registry for compression and baseline methods."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aftermath_kv.pipeline import RunContext

StageHandler = Callable[["RunContext"], None]


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    display_name: str
    description: str
    handlers: dict[str, StageHandler]

    @property
    def capabilities(self) -> tuple[str, ...]:
        return tuple(self.handlers)


_METHODS: dict[str, MethodSpec] = {}


def register_method(spec: MethodSpec) -> None:
    method_id = spec.method_id.lower()
    if method_id in _METHODS:
        raise ValueError(f"Method already registered: {method_id}")
    if method_id != spec.method_id:
        raise ValueError("Method IDs must be lowercase")
    _METHODS[method_id] = spec


def get_method(method_id: str) -> MethodSpec:
    try:
        return _METHODS[method_id.lower()]
    except KeyError as exc:
        available = ", ".join(sorted(_METHODS))
        raise ValueError(f"Unknown method '{method_id}'. Available methods: {available}") from exc


def list_methods() -> tuple[MethodSpec, ...]:
    return tuple(_METHODS[key] for key in sorted(_METHODS))

