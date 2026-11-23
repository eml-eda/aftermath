"""Installed-package paths, separate from user-owned experiment outputs."""

from __future__ import annotations

import importlib.util
import sys
from importlib.resources import files
from pathlib import Path

from aftermath_kv.environment import get_env


def work_root() -> Path:
    """Outputs and subprocesses use the caller's directory, never site-packages."""
    return Path(get_env("WORK_DIR", Path.cwd())).expanduser().resolve()


def config_path(name: str | Path) -> Path:
    """Resolve explicit files first, then configs bundled in a wheel/source tree."""
    name = Path(name).expanduser()
    if name.is_file():
        return name.resolve()
    roots = (Path(__file__).resolve().parents[2] / "configs",
             Path(str(files("aftermath_kv.resources") / "configs")))
    if name.is_absolute():
        raise FileNotFoundError(name)
    relative = str(name).removeprefix("configs/")
    if ".." in Path(relative).parts:
        raise FileNotFoundError(name)
    for root in roots:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Unknown config: {name}")


def module_file(module: str) -> Path:
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError(module)
    return Path(spec.origin).resolve()


def source_key(path: Path) -> str:
    """Stable names for provenance hashes, independent of installation prefix."""
    package = Path(__file__).resolve().parent
    try:
        return "aftermath_kv/" + str(path.resolve().relative_to(package))
    except ValueError:
        return path.name


def python_command(module: str, *args: object) -> list[str]:
    """Build a subprocess command for an installed Python module."""
    if module.endswith(".py") or "/" in module:
        raise ValueError(f"Expected a Python module name: {module}")
    return [sys.executable, "-m", module, *(str(arg) for arg in args)]
