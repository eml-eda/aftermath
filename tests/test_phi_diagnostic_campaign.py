from __future__ import annotations

import json
from pathlib import Path

from aftermath_kv.campaign.phi_diagnostic import _screen_summary
from aftermath_kv.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs/campaigns/phi4_14b_diagnostic.toml"


def test_phi_diagnostic_dry_run(capsys):
    main(["campaign", "phi-diagnostic", "--config", str(CONFIG), "--dry-run"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "microsoft/phi-4"
    assert payload["local_tasks"] == 72
    assert payload["full_pipeline_tasks"] == 7
    assert payload["expected_end_to_end_rows"] == 15
    assert payload["layers"] == [0, 20, 39]
    assert payload["ranks"] == [1020]


def test_phi_screen_winner_requires_complete_coverage():
    rows = [
        {
            "parameterization": "direct_qr",
            "learning_rate": 1e-5,
            "best_loss": 0.2,
            "condition_number": 1.0,
            "elapsed_seconds": 1.0,
        },
        {
            "parameterization": "direct_qr",
            "learning_rate": 3e-5,
            "best_loss": 0.1,
            "condition_number": 1.0,
            "elapsed_seconds": 1.0,
        },
    ]
    summary, winners = _screen_summary(
        rows, learning_rates=(1e-5, 3e-5), expected_cells=2
    )

    assert len(summary) == 4
    assert "direct_qr" not in winners
