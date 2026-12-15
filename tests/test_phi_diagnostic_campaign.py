from __future__ import annotations


from aftermath_kv.campaign.phi_diagnostic import _screen_summary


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
