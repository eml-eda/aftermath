"""Protocol controls preserve the fixed prefix and mask unsafe token tails."""

import pytest
import torch

from aftermath_kv.benchmarks.benchmark_recalkv_paper_protocol import (
    FixedAppendCache,
    tail_mask_source,
)
from aftermath_kv.reporting.summarize_recalkv_paper_protocol import summarize


def test_tail_mask_derivation_is_exact_and_fails_closed():
    original = "x = tl.load(X_ptrs)\nother_code()\ntl.store(O_ptrs, abx[None, :])\n"
    derived = tail_mask_source(original)
    assert original.count("mask=") == 0
    assert derived.count("mask=") == 2
    assert "other_code()" in derived
    with pytest.raises(ValueError, match="Unexpected"):
        tail_mask_source(derived)
    with pytest.raises(ValueError, match="Unexpected"):
        tail_mask_source(original + original)


def test_fixed_append_cache_matches_initial_query_length_without_growth():
    cache = FixedAppendCache()
    keys = torch.arange(24).reshape(1, 2, 3, 4).float()
    values = torch.ones(1, 2, 3, 7)
    cache.update(keys, values, 0)
    assert cache.get_seq_length() == 3
    assert cache.get_usable_length(1) == 3
    for value in [2, 3, 4]:
        k, v = cache.update(torch.full((1, 2, 1, 4), value),
                            torch.full((1, 2, 1, 7), value), 0)
        torch.testing.assert_close(k[..., :3, :], keys)
        torch.testing.assert_close(v[..., :3, :], values)
        assert k.shape[-2] == v.shape[-2] == cache.get_seq_length() == 4
        assert cache.get_usable_length(1) == 3
        assert torch.all(k[..., -1, :] == value)
    with pytest.raises(ValueError, match="single-token"):
        cache.update(keys, values, 0)


def protocol_report():
    rows = []
    for policy in ["fixed", "growing"]:
        for timer in ["per_call", "whole_loop"]:
            for round_id in range(3):
                for path, duration in [("native_eager", 2.0), ("compressed", 1.0)]:
                    rows.append({"cache_policy": policy, "timer": timer, "round": round_id,
                                 "pathway": path, "nominal_prefix": 128,
                                 "mean_ms": duration + 0.1 * round_id})
    return {"status": "succeeded", "rounds": 3, "lengths": [128],
            "retained_ratio": 0.296875, "rows": rows}


def test_summary_pairs_all_rounds_without_mixing_policies():
    rows = summarize(protocol_report())
    assert len(rows) == 4
    assert all(row["speedup"] == pytest.approx(2.1 / 1.1) for row in rows)
    assert all(row["native_round_std_ms"] == pytest.approx(0.1) for row in rows)


@pytest.mark.parametrize("failure", ["failed", "missing", "duplicate"])
def test_summary_refuses_failed_or_incomplete_data(failure):
    report = protocol_report()
    if failure == "failed":
        report["status"] = "failed"
    elif failure == "missing":
        report["rows"].pop()
    else:
        report["rows"].append(report["rows"][-1])
    with pytest.raises(ValueError):
        summarize(report)
