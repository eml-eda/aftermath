"""PALU inference plugin; importing it does not import vLLM or CUDA."""

VLLM_VERSION = "0.30.0"


def register() -> None:
    """Register only our architectures, leaving standard models untouched."""
    from importlib.metadata import version

    if version("vllm") != VLLM_VERSION:
        raise RuntimeError(f"palu-vllm requires vllm=={VLLM_VERSION}")
    from vllm import ModelRegistry

    ModelRegistry.register_model("PaluQwen3ForCausalLM", "palu_vllm.model:PaluForCausalLM")
    ModelRegistry.register_model("PaluLlamaForCausalLM", "palu_vllm.model:PaluForCausalLM")
