"""Audit saved vLLM prefixes using the independently installed training runtime.

No generation, decomposition, optimization, or vLLM installation is required.
All three comparisons use the same token prefix at each output step.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch

from aftermath_kv.runtime.inference_reference import run


def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a, b = actual.double(), expected.double()
    return {
        "relative_l2": float((a - b).norm() / b.norm().clamp_min(1e-12)),
        "maximum_absolute_error": float((a - b).abs().max()),
        "top1_agreement": bool(a.argmax() == b.argmax()),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
    }


@contextmanager
def numerical_mode(strict: bool):
    """Isolate GEMM reduction precision; do not change factor storage dtype."""
    backend = torch.backends.cuda.matmul
    names = ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction")
    previous = {name: getattr(backend, name) for name in names}
    try:
        if strict:
            for name in names:
                setattr(backend, name, False)
        yield {name: getattr(backend, name) for name in names}
    finally:
        for name, value in previous.items():
            setattr(backend, name, value)


def comparison_rows(cases: list[dict], references: list[dict], mode: str) -> list[dict]:
    rows = []
    for case_index, (case, reference) in enumerate(zip(cases, references, strict=True)):
        engine = case["engine_logits"]
        cached = reference["cached_logits"]
        if len(engine) != len(case["generated_ids"]) or len(engine) != len(cached):
            raise ValueError("Saved logits and generated steps are not aligned")
        for step in range(len(engine)):
            uncached = reference["uncached_logits"][step]
            for comparison, actual, expected in (
                ("engine_vs_cached", engine[step], cached[step]),
                ("engine_vs_uncached", engine[step], uncached),
                ("cached_vs_uncached", cached[step], uncached),
            ):
                rows.append(
                    {
                        "mode": mode,
                        "case": case_index,
                        "prompt_length": len(case["prompt_ids"]),
                        "step": step,
                        "prefix_length": len(case["prompt_ids"]) + step,
                        "comparison": comparison,
                        **metrics(actual, expected),
                    }
                )
    return rows


def summarize(rows: list[dict], threshold: float) -> list[dict]:
    results = []
    for key in sorted({(r["mode"], r["case"], r["comparison"]) for r in rows}):
        selected = [r for r in rows if (r["mode"], r["case"], r["comparison"]) == key]
        worst = max(selected, key=lambda r: r["relative_l2"])
        failures = [r for r in selected if not r["finite"] or r["relative_l2"] > threshold]
        results.append(
            {
                "mode": key[0],
                "case": key[1],
                "comparison": key[2],
                "prompt_length": worst["prompt_length"],
                "maximum_relative_l2": worst["relative_l2"],
                "worst_step": worst["step"],
                "first_failing_step": failures[0]["step"] if failures else None,
                "failing_steps": len(failures),
                "steps": len(selected),
                "top1_agreement": sum(r["top1_agreement"] for r in selected) / len(selected),
                "finite": all(r["finite"] for r in selected),
            }
        )
    return results


def diagnose(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "decode_diagnostic.json").exists():
        raise FileExistsError("Choose a new output directory to preserve previous diagnostics")
    cases = torch.load(args.engine_logits, map_location="cpu", weights_only=True)
    if not cases:
        raise ValueError("No saved validation cases")
    if args.steps is not None:
        if args.steps < 2:
            raise ValueError("--steps must be at least 2")
        cases = [
            {
                **c,
                "generated_ids": c["generated_ids"][: args.steps],
                "engine_logits": c["engine_logits"][: args.steps],
            }
            for c in cases
        ]
    report = {
        "status": "running",
        "checkpoint": str(args.checkpoint.absolute()),
        "engine_logits": str(args.engine_logits.absolute()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "threshold": 0.01,
        "note": "Strict mode changes GEMM reduction precision, not weight/cache dtype. "
        "Eager mode is diagnostic only, not a proposed production replacement for SDPA.",
        "modes": {},
    }
    rows = []
    report_path = args.output / "decode_diagnostic.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="palu-decode-audit-") as temporary:
        root = Path(temporary)
        request = root / "request.pt"
        torch.save(cases, request)
        for mode in args.modes:
            implementation = "eager" if mode == "eager_strict" else "sdpa"
            print(
                f"Auditing {mode}: {sum(len(c['generated_ids']) for c in cases)} prefixes",
                flush=True,
            )
            try:
                with numerical_mode(mode != "sdpa_default") as settings:
                    output = root / f"{mode}.pt"
                    run(
                        args.checkpoint,
                        request,
                        output,
                        all_uncached_steps=True,
                        attention_implementation=implementation,
                    )
                references = torch.load(output, map_location="cpu", weights_only=True)
                rows.extend(comparison_rows(cases, references, mode))
                report["modes"][mode] = {"status": "succeeded", "settings": settings}
                del references
            except Exception as exc:
                report["modes"][mode] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            report["comparisons"] = summarize(rows, report["threshold"])
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            if rows:
                with (args.output / "per_step.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    report["status"] = (
        "complete"
        if all(m["status"] == "succeeded" for m in report["modes"].values())
        else "complete_with_failures"
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Reports: {args.output}")
    if report["status"] != "complete":
        raise RuntimeError("Diagnostic modes failed; inspect decode_diagnostic.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--engine-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--steps", type=int, help="Optional prefix-step limit for a first screening"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["sdpa_default", "sdpa_strict"],
        choices=["sdpa_default", "sdpa_strict", "eager_strict"],
    )
    diagnose(parser.parse_args())


if __name__ == "__main__":
    main()
