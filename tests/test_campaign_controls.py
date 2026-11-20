from __future__ import annotations

import json

from aftermath_kv.campaign_controls import math_pause_for_output, pause_math


def test_math_pause_is_scoped_and_preserves_existing_results(tmp_path):
    campaign = tmp_path / "campaign"
    output = campaign / "reports/results/qwen3_8b/palu/target_kv_ratio_0.9"
    output.mkdir(parents=True)
    result = output / "results_aime25.json"
    result.write_text("existing evidence")
    assert math_pause_for_output(output, ["aime25"]) is None
    marker = pause_math(campaign, "audit prompting and generation budget")
    assert json.loads(marker.read_text())["tasks"] == ["aime25", "hendrycks_math500"]
    assert math_pause_for_output(output, ["aime25"]) == marker
    assert math_pause_for_output(output, ["hendrycks_math500"]) == marker
    assert math_pause_for_output(output, ["mmlu"]) is None
    assert math_pause_for_output(tmp_path / "other", ["aime25"]) is None
    assert math_pause_for_output(None, ["aime25"]) is None
    assert result.read_text() == "existing evidence"
