"""Canonical public names and the paper recipe remain consistent."""

import tomllib
from pathlib import Path

from aftermath_kv import __version__, reproduce
from aftermath_kv.campaign.cache_composition import parse_args
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.environment import get_env
from aftermath_kv.paths import config_path


def test_quickstart_preserves_paper_hyperparameters(tmp_path):
    config = ExperimentConfig.from_toml(config_path("aftermath-qwen3-8b.toml"))
    plan = reproduce.make_plan(config_path("paper/short/qwen3_8b.toml"), tmp_path, ("aftermath",))
    paper = next(job.config for job in plan if job.stage == "build" and job.ratio == .7)
    for field in ("model", "calibration", "update", "runtime", "evaluation", "seed"):
        assert getattr(config, field) == getattr(paper, field)
    expected = dict(paper.options_for("palu"))
    expected.pop("shared_state_dir")
    assert config.options_for("palu") == expected


def test_distribution_has_only_public_entrypoints():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    assert project["name"] == "aftermath-kv"
    assert project["version"] == __version__
    assert project["scripts"] == {
        "aftermath-kv": "aftermath_kv.cli:main",
        "aftermath-evaluate": "aftermath_kv.evaluation.evaluate:main",
        "aftermath-paper": "aftermath_kv.reproduce:main",
    }


def test_public_method_id_and_plot_label():
    from aftermath_kv.reporting.plot_method_overview import METHOD_ORDER, STYLES

    assert parse_args(["--method", "aftermath"]).method == "aftermath"
    assert METHOD_ORDER.count("aftermath") == 1
    assert STYLES["aftermath"]["label"] == "AfterMath"
    assert STYLES["palu"]["label"] == "PALU"


def test_environment_uses_public_prefix(monkeypatch):
    monkeypatch.setenv("AFTERMATH_DATA_DIR", "configured")
    assert get_env("DATA_DIR") == get_env("AFTERMATH_DATA_DIR") == "configured"
