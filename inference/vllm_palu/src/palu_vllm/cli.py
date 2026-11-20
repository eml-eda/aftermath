"""Public commands deliberately keep training and inference environments separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="PALU/AfterMath paged vLLM inference")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Convert a retained checkpoint without retraining")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="Verify an immutable engine bundle")
    verify.add_argument("--model", type=Path, required=True)
    validate = commands.add_parser(
        "validate", help="Compare engine logits with the training runtime"
    )
    validate.add_argument("--model", type=Path, required=True)
    validate.add_argument("--reference-python", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--lengths", type=int, nargs="+", default=[128, 4096, 16384, 32768])
    validate.add_argument("--steps", type=int, default=128)
    validate.add_argument("--tokens", type=Path, help="Optional JSON array of held-out token IDs")
    validate.add_argument(
        "--text-file", type=Path, help="Varied text for real-model numerical validation"
    )
    validate.add_argument(
        "--backend",
        choices=[
            "reference",
            "triton",
            "sdpa",
            "triton_decode",
            "triton_materialized",
            "triton_efficient",
            "triton_epilogue",
            "triton_cutlass",
            "triton_cutlass_zero8",
            "triton_compatible8",
            "triton_compatible8_materialized",
            "triton_scores",
            "triton_palu_library",
        ],
        default="sdpa",
    )
    validate.add_argument("--numerics", choices=["native", "hf"])
    validate.add_argument("--decode-splits", type=int, choices=[1, 2, 4, 8, 16])
    validate.add_argument("--max-num-batched-tokens", type=int, default=2048)
    validate.add_argument("--kv-cache-memory-bytes", type=int)
    validate.add_argument("--graphs", action="store_true")
    validate.add_argument("--all-uncached-steps", action="store_true")
    validate.add_argument("--skip-uncached", action="store_true",
                          help="Keep the full cached-logit gate; omit full-prefix diagnostics")
    benchmark = commands.add_parser("benchmark", help="Run or resume independent performance cells")
    benchmark.add_argument("--config", type=Path, required=True)
    benchmark.add_argument("--dry-run", action="store_true")
    benchmark.add_argument("--retry-failed", action="store_true")
    doctor = commands.add_parser(
        "doctor", help="Check environment and synthetic Triton correctness"
    )
    doctor.add_argument("--output", type=Path, default=Path("artifacts/inference/doctor.json"))
    plot = commands.add_parser("plot", help="Plot successful benchmark cells")
    plot.add_argument("--results", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="Export a multi-ratio PALU/AfterMath comparison")
    prepare.add_argument("--palu-root", type=Path, required=True)
    prepare.add_argument("--palu-plus-plus-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--ratios", type=float, nargs="+", default=[0.9, 0.8, 0.7, 0.6])
    all_validation = commands.add_parser(
        "validate-campaign", help="Validate all exported models independently"
    )
    all_validation.add_argument("--config", type=Path, required=True)
    all_validation.add_argument("--reference-python", type=Path, required=True)
    all_validation.add_argument("--steps", type=int, default=128)
    micro = commands.add_parser("microbenchmark", help="CUDA-event attention-only measurements")
    micro.add_argument("--model", type=Path, required=True)
    micro.add_argument("--output", type=Path, required=True)
    micro.add_argument("--layer", type=int, default=0)
    micro.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 16384, 32768])
    micro.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    micro.add_argument("--repeats", type=int, default=100)
    cell = commands.add_parser("_cell", help=argparse.SUPPRESS)
    cell.add_argument("--spec", type=Path, required=True)
    cell.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command in {"export", "verify"}:
        from palu_vllm.bundle import export_bundle
        from palu_vllm.bundle import verify_bundle

        result = (
            export_bundle(args.checkpoint, args.output)
            if args.command == "export"
            else verify_bundle(args.model)
        )
    elif args.command == "validate":
        from palu_vllm.validation import validate

        result = validate(
            args.model.resolve(),
            args.reference_python.expanduser().absolute(),
            args.output.resolve(),
            args.lengths,
            args.steps,
            args.backend,
            args.tokens,
            args.graphs,
            text_file=args.text_file,
            all_uncached_steps=args.all_uncached_steps,
            numerics=args.numerics,
            max_num_batched_tokens=args.max_num_batched_tokens,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            decode_splits=args.decode_splits,
            skip_uncached=args.skip_uncached,
        )
    elif args.command == "benchmark":
        from palu_vllm.benchmark import run_campaign

        result = run_campaign(args.config, args.dry_run, args.retry_failed)
    elif args.command == "_cell":
        from palu_vllm.benchmark import measure_cell

        measure_cell(json.loads(args.spec.read_text()), args.output)
        return
    elif args.command == "plot":
        from palu_vllm.plotting import plot_results

        result = plot_results(args.results, args.output)
    elif args.command == "prepare":
        from palu_vllm.prepare import prepare

        result = prepare(args.palu_root, args.palu_plus_plus_root, args.output, args.ratios)
    elif args.command == "validate-campaign":
        from palu_vllm.validation import validate_campaign

        result = validate_campaign(args.config, args.reference_python, args.steps)
    elif args.command == "microbenchmark":
        from palu_vllm.microbenchmark import benchmark

        result = benchmark(
            args.model, args.output, args.layer, args.lengths, args.batches, args.repeats
        )
    else:
        from palu_vllm.doctor import diagnose

        result = diagnose(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
