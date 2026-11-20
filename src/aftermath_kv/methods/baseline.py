"""Uncompressed baseline method."""

from aftermath_kv.methods.common import evaluate_model
from aftermath_kv.registry import MethodSpec, register_method


def evaluate(context) -> None:
    evaluate_model(context, context.config.model.model_id, context.paths.results)


register_method(
    MethodSpec(
        method_id="baseline",
        display_name="Baseline",
        description="Uncompressed Hugging Face model",
        handlers={"evaluate": evaluate},
    )
)

