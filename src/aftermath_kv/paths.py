"""Installed-package paths, separate from user-owned experiment outputs."""

from __future__ import annotations

import importlib.util
import json
import sys
from importlib.resources import files
from pathlib import Path

from aftermath_kv.environment import get_env

COMMAND_MODULES = {
    "main_training.py": "aftermath_kv.commands.main_training",
    "build_compressed_model.py": "aftermath_kv.commands.build_compressed_model",
    "build_eigen_model.py": "aftermath_kv.commands.build_eigen_model",
    "eigen_budget.py": "aftermath_kv.commands.eigen_budget",
    "palu_pipeline.py": "aftermath_kv.commands.palu_pipeline",
    "recalkv_pipeline.py": "aftermath_kv.commands.recalkv_pipeline",
    "matryoshka_native.py": "aftermath_kv.commands.matryoshka_native",
    "plots/extract_svd_bases.py": "aftermath_kv.reporting.extract_svd_bases",
    "plots/extract_palu_bases.py": "aftermath_kv.reporting.extract_palu_bases",
    "plots/plot_results.py": "aftermath_kv.reporting.plot_results",
    "eval/evaluate.py": "aftermath_kv.evaluation.evaluate",
    "quantization/fake_quant_ppl.py": "aftermath_kv.cache.fake_quant_ppl",
}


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
    # Old release commands used loose model configs in configs/. Only redirect
    # that exact location; a missing arbitrary absolute path must still fail.
    if name.is_absolute():
        for root in roots:
            if name.parent == root:
                relocated = root / "models" / name.name
                if relocated.is_file():
                    return relocated
        raise FileNotFoundError(name)
    relative = str(name).removeprefix("configs/")
    if ".." in Path(relative).parts:
        raise FileNotFoundError(name)
    for root in roots:
        candidates = [root / relative]
        if len(Path(relative).parts) == 1:
            candidates.append(root / "models" / relative)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Unknown config: {name}")


def module_file(module: str) -> Path:
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError(module)
    return Path(spec.origin).resolve()


def source_file(legacy_path: str) -> Path:
    """Resolve legacy provenance names without depending on a checkout layout."""
    legacy_path = legacy_path.replace("aftermath_kv/", "stief_attention/", 1)
    mapping = json.loads(files("aftermath_kv.resources").joinpath("source_modules.json").read_text())
    if legacy_path in {"stief_attention/campaign/phi_recovery.py", "stief_attention/campaign/phi_tuned_short.py"}:
        return module_file("aftermath_kv.research.common")
    if legacy_path not in mapping:
        raise ValueError(f"Unknown source path: {legacy_path}")
    return module_file(mapping[legacy_path])


def source_key(path: Path) -> str:
    """Stable names for provenance hashes, independent of installation prefix."""
    package = Path(__file__).resolve().parent
    try:
        return "aftermath_kv/" + str(path.resolve().relative_to(package))
    except ValueError:
        return path.name


def python_command(module_or_script: str, *args: object) -> list[str]:
    module = COMMAND_MODULES.get(module_or_script, module_or_script)
    if module.endswith(".py") or "/" in module:
        raise ValueError(f"Unknown Python entrypoint: {module_or_script}")
    return [sys.executable, "-m", module, *(str(arg) for arg in args)]
