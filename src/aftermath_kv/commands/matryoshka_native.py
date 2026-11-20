#!/usr/bin/env python3
"""Matched-budget MatryoshkaKV calibration, training, selection, and export."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.decomposition.matryoshka import distillation_loss, rank_schedule
from aftermath_kv.models.matryoshka_runtime import replace_attention_modules


def _loader(args: argparse.Namespace):
    loader, _ = get_loaders(
        args.calib_dataset,
        nsamples=args.nsamples,
        seed=args.seed,
        seqlen=args.seqlen,
        model=args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    return loader


def _update_loader(args: argparse.Namespace):
    if args.update_dataset is None:
        return _loader(args)
    loader, _ = get_loaders(
        args.update_dataset,
        nsamples=args.update_nsamples,
        seed=args.update_seed,
        seqlen=args.update_seqlen,
        model=args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    return loader


def fit(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(args.model, cache_dir=args.cache_dir, revision=args.revision)
    dtype = (
        torch.bfloat16 if device.type == "cuda" and config.model_type == "phi3"
        else torch.float16 if device.type == "cuda"
        else torch.float32
    )
    config = AutoConfig.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision, attn_implementation="eager"
    )
    if config.model_type not in {"llama", "qwen3", "phi3"}:
        raise ValueError(f"MatryoshkaKV does not support {config.model_type!r}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        config=config,
        cache_dir=args.cache_dir,
        revision=args.revision,
        dtype=dtype,
    ).to(device)
    model.eval()
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = replace_attention_modules(model, trainable=True)
    loader = _loader(args)
    for module in modules:
        module.reset_statistics()
        module.mode = "collect"
    with torch.no_grad():
        for input_ids, _ in loader:
            model(input_ids=input_ids.to(device), use_cache=False)
    for module in modules:
        module.finalize_statistics()
        module.mode = "teacher"

    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    num_kv_heads = int(config.num_key_value_heads)
    schedule = rank_schedule(head_dim, args.rank_levels)
    parameters = [
        parameter
        for module in modules
        for factor in (module.key_factor, module.value_factor)
        for parameter in factor.parameters()
    ]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    loader = _update_loader(args)
    generator = random.Random(args.seed)
    metrics_path = Path(args.state_dir) / "training_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    step = 0
    with metrics_path.open("w") as metrics:
        while step < args.steps:
            for input_ids, _ in loader:
                if step >= args.steps:
                    break
                input_ids = input_ids.to(device)
                for module in modules:
                    module.mode = "teacher"
                with torch.no_grad():
                    teacher_logits = model(input_ids=input_ids, use_cache=False).logits
                sampled_ranks = []
                for module in modules:
                    module.sampled_rank_k = [
                        generator.choice(schedule) for _ in range(num_kv_heads)
                    ]
                    module.sampled_rank_v = [
                        generator.choice(schedule) for _ in range(num_kv_heads)
                    ]
                    sampled_ranks.extend(module.sampled_rank_k)
                    sampled_ranks.extend(module.sampled_rank_v)
                    module.mode = "student"
                optimizer.zero_grad(set_to_none=True)
                student_logits = model(input_ids=input_ids, use_cache=False).logits
                loss = distillation_loss(
                    teacher_logits,
                    student_logits,
                    input_ids,
                    temperature=args.temperature,
                    kl_weight=args.kl_weight,
                    ce_weight=args.ce_weight,
                )
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, args.gradient_clip)
                if not torch.isfinite(loss) or not torch.isfinite(gradient_norm):
                    raise FloatingPointError("Non-finite MatryoshkaKV optimization state")
                optimizer.step()
                metrics.write(
                    json.dumps(
                        {
                            "step": step,
                            "loss": float(loss.detach()),
                            "gradient_norm": float(gradient_norm),
                            "mean_sampled_rank": sum(sampled_ranks) / len(sampled_ranks),
                        }
                    )
                    + "\n"
                )
                metrics.flush()
                step += 1
    state = {
        "schema_version": 1,
        "model": args.model,
        "revision": args.revision,
        "head_dim": head_dim,
        "num_kv_heads": num_kv_heads,
        "rank_schedule": schedule,
        "calibration": {
            "dataset": args.calib_dataset,
            "num_samples": args.nsamples,
            "sequence_length": args.seqlen,
            "seed": args.seed,
        },
        "update": {
            "dataset": args.update_dataset or args.calib_dataset,
            "num_samples": args.update_nsamples or args.nsamples,
            "sequence_length": args.update_seqlen or args.seqlen,
            "seed": args.update_seed if args.update_seed is not None else args.seed,
        },
        "layers": [
            {
                "key_basis": module.key_factor().detach().cpu(),
                "value_basis": module.value_factor().detach().cpu(),
                "key_mean": module.key_mean.detach().cpu(),
                "value_mean": module.value_mean.detach().cpu(),
            }
            for module in modules
        ],
    }
    torch.save(state, Path(args.state_dir) / "matryoshka_bases.pt")


def select(args: argparse.Namespace) -> None:
    state = torch.load(
        Path(args.state_dir) / "matryoshka_bases.pt", map_location="cpu", weights_only=True
    )
    head_dim = int(state["head_dim"])
    rank = min(max(round(float(args.target_kv_ratio) * head_dim), 1), head_dim)
    heads = int(state["num_kv_heads"])
    payload = {
        "schema_version": 1,
        "method": "matryoshka_kv",
        "variant": "matched_budget_distillation",
        "projection_site": "post_rope_keys_queries",
        "requested_ratio": args.target_kv_ratio,
        "actual_ratio": rank / head_dim,
        "rank_schedule": list(state["rank_schedule"]),
        "layers": [{"k": [rank] * heads, "v": [rank] * heads} for _ in state["layers"]],
    }
    target = Path(args.state_dir) / f"matryoshka_config_target_{args.target_kv_ratio}.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def build(args: argparse.Namespace) -> None:
    payload = json.loads(Path(args.method_config).read_text())
    trained = torch.load(
        Path(args.state_dir) / "matryoshka_bases.pt", map_location="cpu", weights_only=True
    )
    config = AutoConfig.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision, attn_implementation="eager"
    )
    original = AutoModelForCausalLM.from_pretrained(
        args.model,
        config=config,
        cache_dir=args.cache_dir,
        revision=args.revision,
        dtype=(torch.bfloat16 if config.model_type == "phi3" else torch.float16),
        device_map="cpu",
    )
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    original.save_pretrained(save_dir)
    AutoTokenizer.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision
    ).save_pretrained(save_dir)
    (save_dir / "matryoshka_config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    runtime_state = {
        "schema_version": 1,
        "layers": [
            {
                **layer,
                "rank_k": payload["layers"][index]["k"][0],
                "rank_v": payload["layers"][index]["v"][0],
            }
            for index, layer in enumerate(trained["layers"])
        ],
    }
    torch.save(runtime_state, save_dir / "matryoshka_state.pt")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("stage", choices=("fit", "select", "build"))
    result.add_argument("--model", required=True)
    result.add_argument("--revision")
    result.add_argument("--cache_dir", required=True)
    result.add_argument("--state_dir", required=True)
    result.add_argument("--device", default="0")
    result.add_argument("--calib_dataset", default="wikitext2")
    result.add_argument("--nsamples", type=int, default=128)
    result.add_argument("--seqlen", type=int, default=1024)
    result.add_argument("--seed", type=int, default=2)
    result.add_argument("--update_dataset")
    result.add_argument("--update_nsamples", type=int)
    result.add_argument("--update_seqlen", type=int)
    result.add_argument("--update_seed", type=int)
    result.add_argument("--steps", type=int, default=128)
    result.add_argument("--learning_rate", type=float, default=1e-4)
    result.add_argument("--weight_decay", type=float, default=0.0)
    result.add_argument("--gradient_clip", type=float, default=1.0)
    result.add_argument("--gradient_checkpointing", action="store_true")
    result.add_argument("--rank_levels", type=int, default=8)
    result.add_argument("--temperature", type=float, default=1.0)
    result.add_argument("--kl_weight", type=float, default=0.25)
    result.add_argument("--ce_weight", type=float, default=0.75)
    result.add_argument("--target_kv_ratio", type=float)
    result.add_argument("--method_config")
    result.add_argument("--save_dir")
    return result


def main() -> None:
    args = parser().parse_args()
    from aftermath_kv.runtime.reproducibility import seed_everything
    seed_everything(args.seed)
    if args.stage == "fit":
        fit(args)
    elif args.stage == "select":
        if args.target_kv_ratio is None:
            raise ValueError("--target_kv_ratio is required for select")
        select(args)
    else:
        if not args.method_config or not args.save_dir:
            raise ValueError("--method_config and --save_dir are required for build")
        build(args)


if __name__ == "__main__":
    main()
