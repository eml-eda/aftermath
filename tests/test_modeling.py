import pytest

from aftermath_kv.runtime.loading import low_rank_model_class


@pytest.mark.parametrize(
    ("family", "expected_name"),
    [("llama", "LlamaLowRankForCausalLM"), ("qwen3", "Qwen3LowRankForCausalLM")],
)
def test_generic_export_class(family, expected_name):
    assert low_rank_model_class(family).__name__ == expected_name


def test_generic_export_rejects_unknown_family():
    with pytest.raises(ValueError, match="Unsupported model family"):
        low_rank_model_class("unknown")
