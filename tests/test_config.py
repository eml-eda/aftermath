import re
from pathlib import Path

import pytest

from aftermath_kv.config import ExperimentConfig
from aftermath_kv.paths import config_path


def write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "experiment.toml"
    path.write_text(body)
    return path


def test_config_loads_defaults_and_method_options(tmp_path):
    path = write_config(
        tmp_path,
        """
[experiment]
name = "unit"
seed = 7

[model]
id = "Qwen/Qwen3-8B"
revision = "abc123"
family = "qwen3"

[pipeline]
methods = ["baseline", "stief"]
stages = ["evaluate"]

[method.stief]
epochs = 3
""",
    )

    config = ExperimentConfig.from_toml(path)

    assert config.name == "unit"
    assert config.seed == 7
    assert config.model.revision == "abc123"
    assert config.calibration.num_samples == 128
    assert config.evaluation.max_length == 2048
    assert config.methods == ("baseline", "stief")
    assert config.options_for("stief")["epochs"] == 3


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[model]\nid = ''", "[model].id is required"),
        (
            "[model]\nid = 'x'\nfamily = 'mistral'",
            "[model].family must be auto, llama, qwen3, or phi3",
        ),
        (
            "[model]\nid = 'x'\n[pipeline]\nstages = ['unknown']",
            "Unknown pipeline stages",
        ),
    ],
)
def test_config_rejects_invalid_values(tmp_path, body, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        ExperimentConfig.from_toml(write_config(tmp_path, body))


def test_committed_configs_parse():
    paths = [*Path("configs").glob("*.toml"), *Path("configs/models").glob("*.toml")]
    for path in paths:
        config = ExperimentConfig.from_toml(path)
        assert config.model.cache_dir.name == "hub"


@pytest.mark.parametrize("filename", (
    "qwen3-8b.toml", "qwen3-8b-recalkv-budget.toml", "phi4-14b-recalkv-budget.toml",
))
def test_grouped_model_configs_preserve_previous_paths(filename):
    canonical = config_path(f"models/{filename}")
    assert config_path(filename) == canonical
    assert config_path(f"configs/{filename}") == canonical
    assert config_path(canonical.parent.parent / filename) == canonical
    assert canonical.is_file()


def test_missing_absolute_config_does_not_select_a_bundled_namesake(tmp_path):
    with pytest.raises(FileNotFoundError):
        config_path(tmp_path / "qwen3-8b.toml")


def test_config_loads_separate_update_budget(tmp_path):
    path = write_config(
        tmp_path,
        """
[model]
id = "Qwen/Qwen3-8B"
family = "qwen3"

[calibration]
dataset = "wikitext2"
num_samples = 256
sequence_length = 1024

[update]
dataset = "wikitext2"
num_samples = 256
sequence_length = 2048
seed_offset = 10000
""",
    )
    config = ExperimentConfig.from_toml(path)
    assert config.update is not None
    assert config.update.num_samples == 256
    assert config.update.sequence_length == 2048
    assert config.update.seed_offset == 10000
    assert config.to_dict()["update"]["dataset"] == "wikitext2"


def test_config_without_update_preserves_legacy_payload(tmp_path):
    config = ExperimentConfig.from_toml(write_config(tmp_path, "[model]\nid = 'x'"))
    assert config.update is None
    assert "update" not in config.to_dict()
