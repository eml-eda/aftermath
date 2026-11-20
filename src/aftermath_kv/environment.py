"""AfterMath environment options with backwards-compatible STIEF aliases."""

from __future__ import annotations

import os


def get_env[T](name: str, default: T | None = None) -> str | T | None:
    """Read AFTERMATH_<name>, falling back to STIEF_<name> when absent.

    Accept unprefixed or either prefixed spelling. Resolve at call time so
    subprocesses and tests see the current environment, without mutating it.
    An explicitly empty new variable takes precedence over an old value.
    """
    suffix = name.removeprefix("AFTERMATH_").removeprefix("STIEF_")
    return os.environ.get(f"AFTERMATH_{suffix}", os.environ.get(f"STIEF_{suffix}", default))
