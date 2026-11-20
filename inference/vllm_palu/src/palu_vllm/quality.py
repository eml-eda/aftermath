"""Matched-token decode quality diagnostics, separate from performance timing.

Run prepare/HF in the training environment and engine in the vLLM environment.
Teacher forcing measures original logits before replacing sampling logits with
the prescribed next token. All likelihoods therefore exercise cached decode.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from palu_vllm.benchmark import atomic_json
from palu_vllm.benchmark import software_hardware
from palu_vllm.bundle import canonical_hash
from palu_vllm.bundle import file_hash
from palu_vllm.bundle import verify_bundle


def token_score(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """FP32 negative log likelihood of the original, unrestricted model logits."""
    return F.cross_entropy(logits.float(), target.reshape(-1), reduction="none")


def force_token(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    forced = torch.full_like(logits, -float("inf"))
    return forced.scatter_(1, target.reshape(-1, 1), 0.0)


def prepare(bundle: Path, dataset_cache: Path, output: Path, windows: int, length: int) -> None:
    from datasets import Dataset
    from transformers import AutoTokenizer

    if output.exists():
        raise FileExistsError(output)
    manifest = verify_bundle(bundle)
    tokenizer = AutoTokenizer.from_pretrained(bundle, local_files_only=True)
    paths = {
        "wikitext2": sorted(dataset_cache.glob("Salesforce___wikitext/**/wikitext-test.arrow")),
        "c4": sorted(dataset_cache.glob("allenai___c4/**/c4-validation.arrow")),
    }
    if any(not matches for matches in paths.values()):
        raise FileNotFoundError("WikiText-2 test and C4 validation Arrow caches are required")
    rng = random.Random(1373)
    corpora = {name: Dataset.from_file(str(matches[-1])) for name, matches in paths.items()}
    wiki = tokenizer.encode(
        "\n\n".join(corpora["wikitext2"]["text"]), add_special_tokens=False, verbose=False
    )
    blocks = len(wiki) // length
    if blocks < windows:
        raise ValueError("Not enough disjoint WikiText windows")
    quality_cases = []
    for index, block in enumerate(rng.sample(range(blocks), windows)):
        ids = wiki[block * length : (block + 1) * length]
        quality_cases.append(
            {
                "id": f"wikitext2-{index}",
                "dataset": "wikitext2",
                "offset": block * length,
                "tokens": ids,
            }
        )

    def c4_windows(count, size):
        found = []
        for row in rng.sample(range(len(corpora["c4"])), min(len(corpora["c4"]), 20000)):
            ids = tokenizer.encode(
                corpora["c4"][row]["text"], add_special_tokens=False, verbose=False
            )
            if len(ids) >= size:
                offset = rng.randrange(len(ids) - size + 1)
                found.append({"row": row, "offset": offset, "tokens": ids[offset : offset + size]})
                if len(found) == count:
                    return found
        raise ValueError(f"Not enough C4 documents with {size} tokens")

    for index, case in enumerate(c4_windows(windows, length)):
        quality_cases.append({"id": f"c4-{index}", "dataset": "c4", **case})
    prompts = []
    for size in (128, 1024, 4096):
        for index, offset in enumerate(rng.sample(range(len(wiki) - size + 1), 2)):
            prompts.append(
                {
                    "id": f"wiki-{size}-{index}",
                    "dataset": "wikitext2",
                    "offset": offset,
                    "tokens": wiki[offset : offset + size],
                }
            )
        for index, case in enumerate(c4_windows(2, size)):
            prompts.append({"id": f"c4-{size}-{index}", "dataset": "c4", **case})
    payload = {
        "schema_version": 1,
        "seed": 1373,
        "bundle_id": manifest["bundle_id"],
        "scope": "paired held-out subset; cached teacher-forced decode from one initial token",
        "windows_per_dataset": windows,
        "sequence_length": length,
        "generation_steps": 128,
        "datasets": {
            name: {
                "split": "test" if name == "wikitext2" else "validation",
                "arrow": str(paths[name][-1]),
                "arrow_sha256": file_hash(paths[name][-1]),
                "fingerprint": corpora[name]._fingerprint,
            }
            for name in paths
        },
        "quality_cases": quality_cases,
        "generation_prompts": prompts,
    }
    payload["token_manifest_sha256"] = canonical_hash(payload)
    atomic_json(output, payload)


def install_capture(model):
    """Worker callback: capture pre-sampler logits and actual sequence positions."""
    original = model.compute_logits
    impl = model.model.layers[0].self_attn.attn.impl
    attention = impl.forward
    model._quality_state = {}

    def forward(this, layer, query, key, value, cache, metadata, *args, **kwargs):
        if metadata is None or metadata.seq_lens.numel() != 1:
            raise RuntimeError("Quality capture requires one eager request")
        model._quality_end = int(metadata.seq_lens[0])
        return attention(layer, query, key, value, cache, metadata, *args, **kwargs)

    impl.forward = types.MethodType(forward, impl)

    def compute(this, hidden_states):
        logits = original(hidden_states)
        if logits.shape[0] != 1:
            raise RuntimeError("Quality capture expects one sampling row")
        state = this._quality_state
        if state["mode"] == "teacher":
            step = len(state["nll"])
            if this._quality_end != step + 1 or step >= state["targets"].numel():
                raise RuntimeError("Teacher-forced decode position mismatch")
            target = state["targets"][step : step + 1]
            state["nll"].append(token_score(logits, target)[0].detach())
            state["top1"].append(logits.argmax(-1)[0].detach())
            return force_token(logits, target)
        state["frames"].append(
            {"end": this._quality_end, "logits": logits.detach().half().cpu()[0]}
        )
        return logits

    model.compute_logits = types.MethodType(compute, model)


def set_teacher(model, tokens):
    model._quality_state = {
        "mode": "teacher",
        "targets": torch.tensor(tokens[1:], device=next(model.parameters()).device),
        "nll": [],
        "top1": [],
    }


def set_generation(model):
    model._quality_state = {"mode": "generation", "frames": []}


def collect(model):
    state = model._quality_state
    if state["mode"] == "generation":
        return state["frames"]
    return {
        "nll": torch.stack(state["nll"]).float().cpu().tolist(),
        "top1": torch.stack(state["top1"]).cpu().tolist(),
    }


def aggregate(cases: list[dict]) -> dict:
    result = {}
    for dataset in sorted({case["dataset"] for case in cases}):
        selected = [case for case in cases if case["dataset"] == dataset]
        count = sum(len(case["nll"]) for case in selected)
        nll = sum(sum(case["nll"]) for case in selected) / count
        result[dataset] = {
            "tokens": count,
            "windows": len(selected),
            "nll": nll,
            "perplexity": math.exp(nll),
        }
    return result


@torch.inference_mode()
def evaluate_hf(bundle: Path, manifest_path: Path, output: Path) -> None:
    from transformers import AutoConfig

    from aftermath_kv.runtime.loading import load_palu_model
    from aftermath_kv.decomposition.palu import load_palu_config

    output.mkdir(parents=True, exist_ok=False)
    data = json.loads(manifest_path.read_text())
    manifest = verify_bundle(bundle)
    if manifest["bundle_id"] != data["bundle_id"]:
        raise ValueError("Token manifest belongs to a different checkpoint")
    report = {
        "status": "running",
        "backend": "hf",
        "environment": software_hardware(),
        "token_manifest_sha256": data["token_manifest_sha256"],
        "bundle_id": manifest["bundle_id"],
        "cases": [],
    }
    atomic_json(output / "quality.json", report)
    model = (
        load_palu_model(
            str(bundle),
            config=AutoConfig.from_pretrained(bundle, local_files_only=True),
            palu_config=load_palu_config(bundle),
            dtype="auto",
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    started = time.monotonic()
    for case in data["quality_cases"]:
        tokens = torch.tensor([case["tokens"]], device="cuda")
        cache, losses, top1 = None, [], []
        for position in range(tokens.shape[1] - 1):
            prediction = model(
                tokens[:, position : position + 1], past_key_values=cache, use_cache=True
            )
            cache = prediction.past_key_values
            logits = prediction.logits[:, -1]
            losses.append(token_score(logits, tokens[:, position + 1])[0])
            top1.append(logits.argmax(-1)[0])
        prefill = model(tokens, use_cache=False).logits[:, :-1].float()
        prefill_nll = F.cross_entropy(
            prefill.reshape(-1, prefill.shape[-1]), tokens[:, 1:].reshape(-1)
        ).item()
        report["cases"].append(
            {
                "id": case["id"],
                "dataset": case["dataset"],
                "nll": torch.stack(losses).cpu().tolist(),
                "top1": torch.stack(top1).cpu().tolist(),
                "prefill_nll": prefill_nll,
            }
        )
        report["summary"] = aggregate(report["cases"])
        atomic_json(output / "quality.json", report)
        print(f"hf quality {case['id']}: {np.mean(report['cases'][-1]['nll']):.6f}", flush=True)
        del cache, prediction, prefill
    generations = []
    for case in data["generation_prompts"]:
        prompt = torch.tensor([case["tokens"]], device="cuda")
        cache, generated, logits = None, [], []
        # Match the engine's 2048-token prefill chunks exactly.
        for start in range(0, prompt.shape[1], 2048):
            prediction = model(
                prompt[:, start : start + 2048], past_key_values=cache, use_cache=True
            )
            cache = prediction.past_key_values
        for step in range(data["generation_steps"]):
            current = prediction.logits[:, -1]
            logits.append(current[0].half().cpu())
            token = int(current.argmax(-1)[0])
            generated.append(token)
            if step + 1 < data["generation_steps"]:
                prediction = model(
                    torch.tensor([[token]], device="cuda"), past_key_values=cache, use_cache=True
                )
                cache = prediction.past_key_values
        generations.append(
            {
                "id": case["id"],
                "prompt": case["tokens"],
                "generated": generated,
                "logits": torch.stack(logits),
            }
        )
        print(f"hf generation {case['id']} complete", flush=True)
        del cache, prediction
    torch.save(generations, output / "generations.pt")
    report.update(status="complete", elapsed_seconds=time.monotonic() - started)
    atomic_json(output / "quality.json", report)


@torch.inference_mode()
def evaluate_engine(
    bundle: Path, manifest_path: Path, output: Path, backend: str, reference: Path
) -> None:
    import functools

    from vllm import SamplingParams

    from palu_vllm.benchmark import build_engine
    from palu_vllm.benchmark import shutdown_engine

    output.mkdir(parents=True, exist_ok=False)
    data = json.loads(manifest_path.read_text())
    manifest = verify_bundle(bundle)
    if manifest["bundle_id"] != data["bundle_id"]:
        raise ValueError("Token manifest belongs to a different checkpoint")
    report = {
        "status": "running",
        "backend": backend,
        "environment": software_hardware(),
        "token_manifest_sha256": data["token_manifest_sha256"],
        "bundle_id": manifest["bundle_id"],
        "correctness_certified": False,
        "cases": [],
    }
    atomic_json(output / "quality.json", report)
    engine = None
    started = time.monotonic()
    try:
        max_length = max(
            max(len(case["tokens"]) for case in data["quality_cases"]),
            max(
                len(case["tokens"]) + data["generation_steps"]
                for case in data["generation_prompts"]
            ),
        )
        engine = build_engine(
            {
                "model": str(bundle),
                "dtype": manifest["storage_dtype"],
                "backend": backend,
                "numerics": "hf",
                "max_model_len": max_length,
                "max_num_seqs": 1,
                "max_num_batched_tokens": 2048,
                "kv_cache_memory_bytes": 1073741824,
                "graphs": False,
            }
        )
        engine.apply_model(install_capture)
        for case in data["quality_cases"]:
            engine.apply_model(functools.partial(set_teacher, tokens=case["tokens"]))
            result = engine.generate(
                {"prompt_token_ids": case["tokens"][:1]},
                SamplingParams(
                    temperature=0,
                    max_tokens=len(case["tokens"]) - 1,
                    ignore_eos=True,
                    detokenize=False,
                ),
                use_tqdm=False,
            )[0]
            if list(result.outputs[0].token_ids) != case["tokens"][1:]:
                raise RuntimeError("Teacher forcing did not reproduce the exact token history")
            captured = engine.apply_model(collect)[0]
            if len(captured["nll"]) != len(case["tokens"]) - 1:
                raise RuntimeError("Missing teacher-forced likelihoods")
            report["cases"].append({"id": case["id"], "dataset": case["dataset"], **captured})
            report["summary"] = aggregate(report["cases"])
            atomic_json(output / "quality.json", report)
            print(f"{backend} quality {case['id']}: {np.mean(captured['nll']):.6f}", flush=True)
        references = {
            case["id"]: case
            for case in torch.load(reference, map_location="cpu", weights_only=True)
        }
        generations = []
        for case in data["generation_prompts"]:
            engine.apply_model(set_generation)
            result = engine.generate(
                {"prompt_token_ids": case["tokens"]},
                SamplingParams(
                    temperature=0,
                    max_tokens=data["generation_steps"],
                    ignore_eos=True,
                    detokenize=False,
                ),
                use_tqdm=False,
            )[0]
            generated = list(result.outputs[0].token_ids)
            frames = engine.apply_model(collect)[0]
            frames = [frame for frame in frames if frame["end"] >= len(case["tokens"])]
            if len(generated) != data["generation_steps"] or len(frames) != len(generated):
                raise RuntimeError("Generation capture count mismatch")
            logits = torch.stack([frame["logits"] for frame in frames])
            expected_positions = list(
                range(len(case["tokens"]), len(case["tokens"]) + len(generated))
            )
            if [frame["end"] for frame in frames] != expected_positions:
                raise RuntimeError("Generation positions are not contiguous")
            reference_case = references[case["id"]]
            matching = 0
            for actual, expected in zip(generated, reference_case["generated"], strict=True):
                if actual != expected:
                    break
                matching += 1
            # Include the first differing prediction: its input history still matches.
            common_steps = min(len(generated), matching + 1)
            generations.append(
                {
                    "id": case["id"],
                    "dataset": case["dataset"],
                    "prompt_length": len(case["tokens"]),
                    "generated": generated,
                    "exact_sequence_match": generated == reference_case["generated"],
                    "matching_prefix_tokens": matching,
                    "same_history_steps": common_steps,
                    "metrics": distribution_metrics(
                        logits[:common_steps], reference_case["logits"][:common_steps]
                    ),
                }
            )
            print(
                f"{backend} generation {case['id']}: matching prefix {matching}/{len(generated)}",
                flush=True,
            )
        report.update(
            status="complete", generations=generations, elapsed_seconds=time.monotonic() - started
        )
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if engine is not None:
            shutdown_engine(engine)
        atomic_json(output / "quality.json", report)


def distribution_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """Softmax-invariant centering distinguishes offsets from distribution changes."""
    a, b = actual.double(), expected.double()
    error = a - b
    centered = error - error.mean(-1, keepdim=True)
    denominator = b.norm(dim=-1).clamp_min(1e-12)
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    p, q = log_b.exp(), log_a.exp()
    kl = (p * (log_b - log_a)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    return {
        "steps": a.shape[0],
        "max_relative_l2": float((error.norm(dim=-1) / denominator).max()),
        "max_centered_relative_l2_same_denominator": float(
            (centered.norm(dim=-1) / denominator).max()
        ),
        "mean_squared_error_fraction_removed_by_offset": float(
            1 - centered.square().sum() / error.square().sum().clamp_min(1e-30)
        ),
        "mean_kl_hf_to_engine": float(kl.mean()),
        "max_kl_hf_to_engine": float(kl.max()),
        "mean_total_variation": float(tv.mean()),
        "max_total_variation": float(tv.max()),
        "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).double().mean()),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
    }


def report_results(root: Path, backends: list[str] | None = None) -> None:
    backends = ["sdpa", "triton_decode"] if backends is None else backends
    if not backends or len(set(backends)) != len(backends) or "hf" in backends:
        raise ValueError("Select distinct engine backends; HF is included automatically")
    reports = {
        name: json.loads((root / name / "quality.json").read_text())
        for name in ["hf", *backends]
    }
    if any(report["status"] != "complete" for report in reports.values()):
        raise ValueError("All quality workers must complete before aggregation")
    if len({report["token_manifest_sha256"] for report in reports.values()}) != 1:
        raise ValueError("Quality workers used different token manifests")
    rng = np.random.default_rng(1373)
    rows = []
    for name, report in reports.items():
        for dataset, summary in report["summary"].items():
            ours = [case for case in report["cases"] if case["dataset"] == dataset]
            reference = {case["id"]: case for case in reports["hf"]["cases"]}
            deltas = np.array(
                [np.mean(case["nll"]) - np.mean(reference[case["id"]]["nll"]) for case in ours]
            )
            bootstrap = rng.choice(deltas, (10000, len(deltas)), replace=True).mean(1)
            total = sum(len(case["nll"]) for case in ours)
            agreement = (
                sum(
                    sum(
                        a == b
                        for a, b in zip(case["top1"], reference[case["id"]]["top1"], strict=True)
                    )
                    for case in ours
                )
                / total
            )
            rows.append(
                {
                    "backend": name,
                    "dataset": dataset,
                    **summary,
                    "nll_delta_vs_hf": float(deltas.mean()),
                    "paired_window_bootstrap_95pct_low": float(np.quantile(bootstrap, 0.025)),
                    "paired_window_bootstrap_95pct_high": float(np.quantile(bootstrap, 0.975)),
                    "relative_perplexity_change_percent": float(100 * np.expm1(deltas.mean())),
                    "argmax_agreement_vs_hf": agreement,
                }
            )
    with (root / "perplexity_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    generation_rows = [
        {
            "backend": name,
            **{key: value for key, value in case.items() if key not in {"generated", "metrics"}},
            **case["metrics"],
        }
        for name in backends
        for case in reports[name]["generations"]
    ]
    with (root / "generation_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(generation_rows[0]))
        writer.writeheader()
        writer.writerows(generation_rows)
    atomic_json(
        root / "summary.json",
        {
            "status": "complete",
            "scope": "held-out subset, matched cached decode; numerical gate unchanged",
            "perplexity": rows,
            "generation": generation_rows,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "hf", "engine", "report"])
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-cache", type=Path)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--length", type=int, default=1024)
    backends = ["sdpa", "triton_decode", "triton_compatible8", "triton_compatible8_materialized",
                "triton_scores"]
    parser.add_argument("--backend", choices=backends)
    parser.add_argument("--report-backends", choices=backends, nargs="+")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        if args.command == "prepare":
            prepare(
                args.bundle.resolve(), args.dataset_cache, args.output, args.windows, args.length
            )
        elif args.command == "hf":
            evaluate_hf(args.bundle.resolve(), args.manifest, args.output)
        elif args.command == "engine":
            evaluate_engine(
                args.bundle.resolve(), args.manifest, args.output, args.backend, args.reference
            )
        else:
            report_results(args.output, args.report_backends)
    except BaseException as exc:
        status = args.output / "quality.json"
        if args.command in {"hf", "engine"} and status.is_file():
            report = json.loads(status.read_text())
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            atomic_json(status, report)
        raise


if __name__ == "__main__":
    main()
