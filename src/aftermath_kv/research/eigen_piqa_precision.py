"""Trace the first PIQA forward without changing model computation or weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from aftermath_kv.decomposition.eigen_budget import atomic_json


class TraceComplete(RuntimeError):
    pass


def tensor_stats(tensor: torch.Tensor) -> dict:
    finite = torch.isfinite(tensor)
    valid = tensor[finite].float()
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "nan_count": int(torch.isnan(tensor).sum().item()),
            "inf_count": int(torch.isinf(tensor).sum().item()),
            "finite_abs_max": float(valid.abs().max().item()) if valid.numel() else None}


def main() -> None:
    from aftermath_kv.evaluation import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    original = evaluate.load_model
    report = {"status": "running", "computation_modified": False}
    atomic_json(args.report, report)

    def traced_load(options):
        result = original(options)
        model = result[0]
        report.update(model_path=options.model_path, requested_dtype=options.dtype)

        def fail(name, location, tensor, inputs=None):
            if not torch.isfinite(tensor).all():
                report.update(status="nonfinite", first_invalid_module=name,
                              location=location, tensor=tensor_stats(tensor))
                if inputs is not None:
                    report["module_input"] = tensor_stats(inputs)
                atomic_json(args.report, report)
                raise TraceComplete(f"First non-finite tensor: {name} {location}")

        def capture(module, positional, keyword):
            ids = keyword.get("input_ids", positional[0] if positional else None)
            if ids is not None:
                report["input_ids"] = ids.detach().cpu().tolist()

        model.register_forward_pre_hook(capture, with_kwargs=True)
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) or "RMSNorm" in type(module).__name__:
                def pre_hook(module, inputs, name=name):
                    if inputs and isinstance(inputs[0], torch.Tensor):
                        fail(name, "input", inputs[0])

                def post_hook(module, inputs, output, name=name):
                    if isinstance(output, torch.Tensor):
                        fail(name, "output", output, inputs[0] if inputs else None)

                module.register_forward_pre_hook(pre_hook)
                module.register_forward_hook(post_hook)

        def finished(module, inputs, output):
            fail("model", "logits", output.logits)
            report["status"] = "first_forward_finite"
            atomic_json(args.report, report)
            raise TraceComplete("First evaluation forward was finite")

        model.register_forward_hook(finished)
        return result

    evaluate.load_model = traced_load
    sys.argv = ["aftermath_kv.evaluation.evaluate", *remaining]
    try:
        evaluate.main()
    except TraceComplete as result:
        print(result, flush=True)
    finally:
        evaluate.load_model = original


if __name__ == "__main__":
    main()
