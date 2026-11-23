"""AfterMath environment options."""

from __future__ import annotations

import os


def get_env[T](name: str, default: T | None = None) -> str | T | None:
    """Read AFTERMATH_<name>; accept a suffix or the fully prefixed spelling."""
    suffix = name.removeprefix("AFTERMATH_")
    return os.environ.get(f"AFTERMATH_{suffix}", default)
