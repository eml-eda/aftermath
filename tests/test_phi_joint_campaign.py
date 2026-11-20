"""Bounded campaign gates and input/code provenance, without model downloads."""

import argparse
import json

import pytest
import torch

from aftermath_kv.campaign import phi_joint_distill as campaign
from aftermath_kv.research.phi_grouping import TOPICS
from aftermath_kv.research.phi_preservation import MODEL, REVISION


def scores(multiplier=1.):
    return {name: {"kl": .1*multiplier, "nll": 2., "top1_agreement": .9}
            for name in ["wiki_validation", *[f"instruction_{topic}" for topic in TOPICS]]}


def setup(tmp_path):
    prior, state = tmp_path / "prior", tmp_path / "state"
    data = {"status.json": {"status": "complete"}, "manifest.json": {"test": True},
            "development/g5_old/development.json": scores(),
            "ranks/seed_1/g5.json": {"actual_ratio": .7, "layers": [{"k": [448, 448], "v": [448, 448]}]*40}}
    for name, value in data.items():
        path = prior / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    tokens = prior / "tokens/seed_1/wiki_c4.pt"
    tokens.parent.mkdir(parents=True)
    torch.save(torch.ones(2, 128, dtype=torch.long), tokens)
    probes = prior / "probes/teacher_probes.pt"
    probes.parent.mkdir()
    torch.save([], probes)
    state.mkdir()
    (state / "fisher.json").write_text(json.dumps({"model": MODEL, "revision": REVISION,
                                                   "seed": 1, "nsamples": 256, "seqlen": 1024}))
    return argparse.Namespace(root=tmp_path / "run", prior=prior, state=state, smoke=False,
                              dry_run=False, retain_models=False)


@pytest.mark.parametrize("improves", [False, True])
def test_joint_campaign_gate_and_no_test_feedback(tmp_path, monkeypatch, improves):
    args = setup(tmp_path)
    calls = []

    class Jobs:
        def __init__(self, root, repo):
            self.failures = []

        def run(self, key, command, expected, **kwargs):
            calls.append(key)
            for path in expected:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.name == "development.json":
                    path.write_text(json.dumps(scores(.95 if improves and key.startswith("dev-joint") else 1.)))
                elif path.name.startswith("results_"):
                    task = path.stem.removeprefix("results_")
                    path.write_text(json.dumps({"compression": {"ratio": .7}, "ppl": {task: 6.},
                                               "lm_eval": {task: {"acc,none": .7}}}))
                elif path.suffix == ".pt":
                    torch.save([], path)
                else:
                    path.write_text("{}")
            return True

    monkeypatch.setattr(campaign, "Jobs", Jobs)
    campaign.run(args)
    status = json.loads((args.root / "status.json").read_text())
    assert status["status"] == "complete"
    assert bool(status["winner"]) is improves
    evaluations = [key for key in calls if key.startswith("eval-")]
    assert len(evaluations) == (15 if improves else 0)
    assert calls.index("dev-joint_64") < next((i for i, key in enumerate(calls) if key.startswith("eval-")), len(calls))
    selection = json.loads((args.root / "reports/selection.json").read_text())
    assert selection["benchmark_feedback_used"] is False
    # Changing the corpus must never silently resume old optimizer states.
    torch.save(torch.zeros(2, 128, dtype=torch.long), args.prior / "tokens/seed_1/wiki_c4.pt")
    with pytest.raises(ValueError, match="Source or settings changed"):
        campaign.run(args)
