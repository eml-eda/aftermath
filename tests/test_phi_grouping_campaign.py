"""Adaptive-stage/confirmation tests without downloading or loading an LLM."""

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from aftermath_kv.artifacts import sha256_file
from aftermath_kv.campaign import phi_grouping as campaign
from aftermath_kv.research.phi_grouping import TOPICS


@pytest.mark.parametrize("winner_exists,mixture_fails", [(False, False), (True, False), (True, True)])
def test_adaptive_campaign_gates_advanced_stages_and_resumes(tmp_path, monkeypatch, winner_exists, mixture_fails):
    source = {"method": "palu", "requested_ratio": 0.7, "actual_ratio": 0.7,
              "head_group_size": 5, "rank_block_size": 8,
              "layers": [{"k": [448, 448], "v": [448, 448]} for _ in range(40)]}
    profiles = {seed: {"fisher": source} for seed in (1, 2, 3)}
    monkeypatch.setattr(campaign, "preflight", lambda args: (profiles, {"test": "input"}, None, [1, 2, 3]))
    root = tmp_path / "study"
    def probes(root, source, jobs, smoke):
        path = root / "probes"
        path.mkdir(exist_ok=True)
        (path / "teacher_probes.pt").touch()
        return path
    monkeypatch.setattr(campaign, "prepare_probes", probes)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[:])
        if "aftermath_kv.research.phi_grouping" in command:
            if mixture_fails and "--mixture" in command:
                return SimpleNamespace(returncode=1)
            path = Path(command[command.index("--output-dir")+1])
            path.mkdir(parents=True, exist_ok=True)
            (path / "wiki.pt").touch()
            mixed = "--mixture" in command
            if mixed:
                (path / "wiki_c4.pt").touch()
            (path / "tokens_manifest.json").write_text(json.dumps({
                "wiki_sha256": sha256_file(path / "wiki.pt"),
                "mixture_sha256": sha256_file(path / "wiki_c4.pt") if mixed else None,
            }))
        elif "--model_type" in command:
            assert winner_exists
            assert (root / "reports/selection.json").is_file()
            path = Path(command[command.index("--output_path")+1])
            path.mkdir(parents=True, exist_ok=True)
            task = command[command.index("--tasks")+1]
            (path / f"results_{task}.json").write_text(json.dumps({
                "ppl": {task: 5.0}, "lm_eval": {task: {"acc,none": 0.75}},
                "compression": {"ratio": 0.7},
                "evaluation": {"limit": None, "max_length": 2048, "num_fewshot": 0},
            }))
        else:
            path = Path(command[command.index("--output-dir")+1])
            path.mkdir(parents=True, exist_ok=True)
            if "evaluate" in command:
                value = 0.1 if path.name == "g5_old" else 0.12
                if winner_exists and path.name == "g1_old":
                    value = 0.08
                (path / "development.json").write_text(json.dumps({
                    group: {"tokens": 100, "kl": value, "nll": 2.0, "top1_agreement": 0.8, "teacher_nll": 1.9}
                    for group in ("wiki_validation", *[f"instruction_{name}" for name in TOPICS])
                }))
            else:
                ranks = Path(command[command.index("--rank-config")+1])
                (path / "palu_config.json").write_text(ranks.read_text())
                (path / "phi3_attention_state.pt").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.Jobs.run.__globals__["subprocess"], "run", fake_run)
    args = Namespace(root=root, state_root=tmp_path / "state", prior=tmp_path / "prior", probes_from=None,
                     smoke=False, dry_run=False, retain_models=False, resume_after_code_change=False)
    campaign.run(args)
    status = json.loads((root / "status.json").read_text())
    assert status["status"] == ("complete_with_failures" if mixture_fails else "complete")
    assert bool(status["failures"]) == mixture_fails
    assert status["confirmation_rows"] == (9 if winner_exists else 0)
    advanced = [cmd for cmd in calls if "aftermath_kv.research.phi_block_refine" in cmd]
    assert bool(advanced) == (not winner_exists)
    if not winner_exists:
        assert any("--prefix-artifact" in cmd and "--kl-weight" in cmd for cmd in advanced)
    else:
        assert (root / "reports/paired_summary.csv").is_file()
    if mixture_fails:
        # A failed independent mixture did not prevent the valid grouping
        # candidate's full benchmarks. A later resume retries only missing work.
        assert list((root / "models").glob("seed_*/*/phi3_attention_state.pt"))
        mixture_fails = False
        campaign.run(args)
        assert json.loads((root / "status.json").read_text())["status"] == "complete"
    assert not list((root / "models").glob("seed_*/*/phi3_attention_state.pt"))
    count = len(calls)
    campaign.run(args)
    assert len(calls) == count
