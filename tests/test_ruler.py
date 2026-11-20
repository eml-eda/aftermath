from __future__ import annotations

import json
from argparse import Namespace

import pytest

from aftermath_kv.campaign.ruler import (
    RULER_RESULTS_DIRECTORY,
    _aggregate,
    _config,
    _method_complete,
    _previous_pilot_config_hash,
    _retain_models,
)
from aftermath_kv.evaluation.ruler import (
    TASKS,
    _ensure_lfs_assets,
    _example_prompt,
    _prompt,
    chunked_greedy_generate,
    score_prediction,
)


def test_ruler_task_inventory_is_official_v1():
    assert len(TASKS) == 13
    assert {"niah_single_1", "vt", "cwe", "fwe", "qa_1", "qa_2"} <= set(TASKS)


def test_fractional_string_match_is_case_insensitive():
    assert score_prediction("Answers: ALPHA and beta", ["alpha", "beta"]) == 1.0
    assert score_prediction("alpha only", ["alpha", "beta"]) == 0.5
    assert score_prediction("beta", ["alpha", "beta"], any_reference=True) == 1.0


def test_ruler_dry_run_has_expected_generation_count(capsys):
    from aftermath_kv.cli import main

    main(["campaign", "ruler", "--config", "configs/campaigns/ruler_qwen3_8b.toml", "--dry-run"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_variants"] == 21
    assert payload["generations"] == 54_600
    assert payload["samples_per_task"] == 50


def test_ruler_pilot_dry_run_has_expected_scope(capsys):
    from aftermath_kv.cli import main

    main(
        [
            "campaign",
            "ruler",
            "--config",
            "configs/campaigns/ruler_qwen3_8b_pilot.toml",
            "--dry-run",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "Qwen/Qwen3-8B"
    assert payload["methods"] == [
        "baseline",
        "palu",
        "recalkv",
        "palu_plus_plus",
    ]
    assert payload["ratios"] == [0.7]
    assert payload["model_variants"] == 4
    assert payload["generations"] == 2_080
    assert payload["samples_per_task"] == 10


@pytest.mark.parametrize(
    ("config_path", "model", "methods", "generations"),
    [
        (
            "configs/campaigns/ruler_qwen3_32b_pilot.toml",
            "Qwen/Qwen3-32B",
            ["baseline", "palu", "recalkv", "palu_plus_plus"],
            2_080,
        ),
        (
            "configs/campaigns/ruler_qwen3_8b_refinement_4k_pilot.toml",
            "Qwen/Qwen3-8B",
            ["palu_plus_plus"],
            520,
        ),
    ],
)
def test_new_ruler_pilots_keep_matched_scope(capsys, config_path, model, methods, generations):
    from aftermath_kv.cli import main

    main(["campaign", "ruler", "--config", config_path, "--dry-run"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == model
    assert payload["methods"] == methods
    assert payload["ratios"] == [0.7]
    assert payload["samples_per_task"] == 10
    assert payload["generations"] == generations


def test_four_k_pilot_only_overrides_refinement_length():
    from aftermath_kv.campaign.config import CampaignConfig
    from aftermath_kv.campaign.engine import CampaignRunner

    original = CampaignRunner(
        CampaignConfig.from_toml("configs/campaigns/ruler_qwen3_8b_pilot.toml")
    )
    extended = CampaignRunner(
        CampaignConfig.from_toml(
            "configs/campaigns/ruler_qwen3_8b_refinement_4k_pilot.toml"
        )
    )
    assert not hasattr(_config(original), "refinement_sequence_length")
    assert _config(extended).refinement_sequence_length == 4096
    assert original._base_experiment("primary").calibration == extended._base_experiment(
        "primary"
    ).calibration
    assert original._base_experiment("primary").update == extended._base_experiment(
        "primary"
    ).update


def test_ruler_retains_models_and_skips_completed_evaluations(tmp_path):
    from aftermath_kv.campaign.config import CampaignConfig

    for config_path in (
        "configs/campaigns/ruler_qwen3_32b_pilot.toml",
        "configs/campaigns/ruler_qwen3_8b_refinement_4k_pilot.toml",
    ):
        campaign = CampaignConfig.from_toml(config_path)
        assert campaign.retention == "external_models"
        assert campaign.checkpoint_root is not None

    checkpoint_root = tmp_path / "checkpoints"
    runner = Namespace(
        root=tmp_path / "campaign",
        config=Namespace(
            retention="external_models",
            checkpoint_root=checkpoint_root,
            name="ruler-test",
        ),
    )
    method_root = runner.root / "experiments" / "palu_plus_plus" / "palu"
    model = method_root / "models" / "target_kv_ratio_0.7"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    result = runner.root / RULER_RESULTS_DIRECTORY / "palu_plus_plus" / "0.7"
    result.mkdir(parents=True)
    (result / "COMPLETE").touch()

    assert not _method_complete(runner, "palu_plus_plus", (0.7,))
    _retain_models(runner, "palu_plus_plus", method_root)
    saved = checkpoint_root / "ruler-test" / "palu_plus_plus"
    assert (saved / "target_kv_ratio_0.7" / "config.json").is_file()
    assert (saved / "EXTERNAL_CHECKPOINT_COMPLETE").is_file()
    assert _method_complete(runner, "palu_plus_plus", (0.7,))


def test_ruler_pilot_can_recognize_the_old_direct_qr_config_hash():
    from aftermath_kv.campaign.config import CampaignConfig
    from aftermath_kv.campaign.engine import CampaignRunner, _json_hash

    config = CampaignConfig.from_toml("configs/campaigns/ruler_qwen3_8b_pilot.toml")
    runner = CampaignRunner(config)
    cfg = _config(runner)
    old_ruler = {
        **vars(cfg),
        "method_ids": ("direct_qr", "palu", "palu_plus_plus", "recalkv"),
    }
    old_hash = _json_hash({"campaign": config.to_dict(), "ruler": old_ruler})

    assert _previous_pilot_config_hash(runner, cfg) == old_hash


def test_ruler_uses_raw_base_template_prompt():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("RULER base prompts must not be wrapped as chat")

    assert _prompt(Tokenizer(), "raw RULER prompt") == "raw RULER prompt"


def test_ruler_appends_official_answer_prefix():
    assert _example_prompt({"input": "Question: X?", "answer_prefix": " Answer:"}) == (
        "Question: X? Answer:"
    )
    assert _example_prompt({"input": "Question: X?"}) == "Question: X?"


def test_ruler_aggregation_ignores_previous_prompt_protocol(tmp_path, monkeypatch):
    import csv

    import aftermath_kv.campaign.ruler as campaign_ruler

    header = (
        "length,task,category,samples,score,mean_prompt_tokens,total_seconds,peak_gpu_memory_gib\n"
    )
    old_result = tmp_path / "results" / "baseline" / "1.0" / "task_scores.csv"
    new_result = tmp_path / RULER_RESULTS_DIRECTORY / "baseline" / "1.0" / "task_scores.csv"
    for path, score in ((old_result, 0.0), (new_result, 1.0)):
        path.parent.mkdir(parents=True)
        path.write_text(header + f"4096,qa_1,qa,10,{score},3900,2,20\n")
    monkeypatch.setattr(campaign_ruler, "plot_ruler", lambda *_args: None)

    _aggregate(tmp_path)
    with (tmp_path / "reports" / "ruler_task_scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert float(rows[0]["score"]) == 1.0


def test_ruler_fetches_git_lfs_pointer_asset(tmp_path, monkeypatch):
    import hashlib

    import aftermath_kv.evaluation.ruler as ruler

    payload = json.dumps({"0": "alpha"}).encode()
    relative = "scripts/data/synthetic/json/english_words.json"
    destination = tmp_path / relative
    destination.parent.mkdir(parents=True)
    destination.write_text("version https://git-lfs.github.com/spec/v1\n")
    monkeypatch.setattr(
        ruler,
        "RULER_LFS_ASSETS",
        {relative: ("https://example.invalid/words.json", hashlib.sha256(payload).hexdigest())},
    )
    monkeypatch.setattr("urllib.request.urlretrieve", lambda _url, path: path.write_bytes(payload))

    _ensure_lfs_assets(tmp_path)
    assert json.loads(destination.read_text()) == {"0": "alpha"}


def test_chunked_generation_rejects_prompt_over_context():
    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            return "prompt"

        def __call__(self, *args, **kwargs):
            import torch

            return Namespace(input_ids=torch.ones((1, 10), dtype=torch.long))

    with pytest.raises(ValueError, match="exceeding context length"):
        chunked_greedy_generate(
            None, Tokenizer(), "x", "cpu", chunk_size=4, max_new_tokens=3, context_length=12
        )
