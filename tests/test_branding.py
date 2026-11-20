"""AfterMath naming must not alter algorithms, artifact IDs, or import identity."""

from __future__ import annotations

import importlib
import json
import os
import pickle
import subprocess
import sys
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

from aftermath_kv import __version__, reproduce
from aftermath_kv.campaign.cache_composition import parse_args
from aftermath_kv.cli import build_parser
from aftermath_kv.config import ExperimentConfig, ModelConfig
from aftermath_kv.environment import get_env
from aftermath_kv.paths import config_path, source_file


@pytest.mark.parametrize("legacy,canonical", (
    ("stief_attention", "aftermath_kv"),
    ("stief_attention.config", "aftermath_kv.config"),
    ("stief_attention.registry", "aftermath_kv.registry"),
    ("stief_attention.methods.palu", "aftermath_kv.methods.palu"),
    ("stief_attention.palu_finetune", "aftermath_kv.training.palu"),
    ("stief_attention.palu", "aftermath_kv.decomposition.palu"),
    ("stief_attention.campaign.weekend_short", "aftermath_kv.campaign.short_benchmarks"),
))
def test_legacy_imports_share_canonical_objects(legacy, canonical):
    assert importlib.import_module(legacy) is importlib.import_module(canonical)


def test_legacy_pickle_global_resolves_without_renaming_saved_files():
    # A trusted in-memory protocol-0 fixture representing the old qualified path.
    assert pickle.loads(b"cstief_attention.config\nModelConfig\n.") is ModelConfig


def test_resources_and_source_paths_keep_legacy_lookups():
    assert files("stief_attention.resources").joinpath("c4_windows.json").read_bytes() == (
        files("aftermath_kv.resources").joinpath("c4_windows.json").read_bytes()
    )
    assert source_file("stief_attention/palu_finetune.py") == source_file("aftermath_kv/palu_finetune.py")
    assert source_file("stief_attention/palu_finetune.py").name == "palu.py"


@pytest.mark.parametrize("order", (
    ("stief_attention.methods", "aftermath_kv.methods"),
    ("aftermath_kv.methods", "stief_attention.methods"),
))
def test_fresh_process_import_order_does_not_register_twice(order, tmp_path):
    program = (
        f"import {order[0]}; import {order[1]}; "
        "from stief_attention.registry import list_methods as old; "
        "from aftermath_kv.registry import list_methods as new; "
        "assert old is new; assert len({m.method_id for m in old()}) == len(new())"
    )
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_legacy_module_cli_matches_new_cli(tmp_path):
    outputs = []
    for package in ("stief_attention", "aftermath_kv"):
        result = subprocess.run([sys.executable, "-m", f"{package}.cli", "methods"],
                                cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
    assert "AfterMath" in outputs[0] and "StiefAttention" in outputs[0]


def test_public_name_resolves_to_identical_recipe_and_storage_ids(tmp_path):
    profile = config_path("paper/short/qwen3_8b.toml")
    assert reproduce.make_plan(profile, tmp_path, ("aftermath",)) == reproduce.make_plan(
        profile, tmp_path, ("palu_plus_plus",)
    )
    assert parse_args(["--method", "aftermath"]).method == "palu_plus_plus"
    args = build_parser().parse_args([
        "campaign", "matched", "--config", "unused.toml", "--matched-partition", "aftermath",
    ])
    assert args.matched_partition == "palu_plus_plus"


def test_quickstart_preserves_paper_hyperparameters(tmp_path):
    config = ExperimentConfig.from_toml(config_path("aftermath-qwen3-8b.toml"))
    plan = reproduce.make_plan(config_path("paper/short/qwen3_8b.toml"), tmp_path, ("aftermath",))
    paper = next(job.config for job in plan if job.stage == "build" and job.ratio == .7)
    for field in ("model", "calibration", "update", "runtime", "evaluation", "seed"):
        assert getattr(config, field) == getattr(paper, field)
    expected = dict(paper.options_for("palu"))
    expected.pop("shared_state_dir")
    assert config.options_for("palu") == expected


def test_environment_aliases_and_precedence(monkeypatch):
    monkeypatch.delenv("AFTERMATH_DATA_DIR", raising=False)
    monkeypatch.delenv("STIEF_DATA_DIR", raising=False)
    assert get_env("DATA_DIR", "fallback") == "fallback"
    monkeypatch.setenv("STIEF_DATA_DIR", "old")
    assert get_env("DATA_DIR") == "old"
    monkeypatch.setenv("AFTERMATH_DATA_DIR", "new")
    assert get_env("DATA_DIR") == get_env("STIEF_DATA_DIR") == get_env("AFTERMATH_DATA_DIR") == "new"
    monkeypatch.setenv("AFTERMATH_DATA_DIR", "")
    assert get_env("DATA_DIR") == ""


def test_launcher_environment_prefers_new_interpreter_without_mutating_env(tmp_path):
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "AFTERMATH_PYTHON": "/new/python", "STIEF_PYTHON": "/old/python",
                   "AFTERMATH_LOGGER": "none", "STIEF_LOGGER": "tensorboard"}
    result = subprocess.run(["bash", "-c", 'source "$1"; printf "%s\\n" "$aftermath_python" "$AFTERMATH_LOGGER"',
                             "test", str(root / "scripts/_python.sh")], env=environment,
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ["/new/python", "none"]


def test_distribution_entrypoints_and_version():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    assert project["name"] == "aftermath-kv" and project["version"] == __version__
    for public, legacy in (("aftermath-kv", "stief-attention"),
                           ("aftermath-evaluate", "stief-evaluate"),
                           ("aftermath-paper", "stief-paper")):
        assert project["scripts"][public] == project["scripts"][legacy]


def test_labels_change_but_stief_and_palu_baselines_do_not():
    from aftermath_kv.reporting.plot_method_overview import STYLES
    from aftermath_kv.reporting.plot_results import STYLES as LEGACY_STYLES

    for method in ("aftermath", "palu_plus_plus", "palu_decoder_refined"):
        assert STYLES[method]["label"] == "AfterMath"
    assert STYLES["palu"]["label"] == "PALU"
    assert LEGACY_STYLES["stief"]["label"] == "StiefAttention"
    manifest = json.loads(files("aftermath_kv.resources").joinpath("paper_manifest.json").read_text())
    assert manifest["method_name"] == "AfterMath"
