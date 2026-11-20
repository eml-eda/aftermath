"""Controlled Phi recovery: constrained values, compressed prefixes and dev KL."""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.artifacts import write_artifact_manifest
from aftermath_kv.data.calibration import load_wikitext_dataset
from aftermath_kv.decomposition.palu import fuse_value_projection, load_palu_config
from aftermath_kv.models.modeling_phi3_compressed import Phi3PaluAttention, attention_states
from aftermath_kv.research.phi_fullrank_precision import UnfoldedValueOutput
from aftermath_kv.research.phi_hparam_screen import _attention, _forward, nonoverlapping_windows
from aftermath_kv.research.phi_streaming import _load
from aftermath_kv.runtime.loading import load_palu_model
from aftermath_kv.training.losses import append_jsonl
from aftermath_kv.training.palu import _capture_first_layer_inputs, refine_layer

MODEL = "microsoft/phi-4"
REVISION = "932b33c0ec9ca189badeb22480721a8de9d0e006"


@dataclass(frozen=True)
class Variant:
    steps: int = 64
    learning_rate: float = 1e-5
    loss: str = "layer_normalized"
    output_lr_scale: float = 1.0
    gradient_clip: float = 1.0
    constrained_values: bool = False
    compressed_prefix: bool = False
    anchor_strength: float = 0.0


VARIANTS = {
    "palu": Variant(steps=0),
    "old_recipe": Variant(),
    "aggressive_recipe": Variant(steps=256, learning_rate=3e-5, loss="relative",
                                 output_lr_scale=0.1, gradient_clip=0.1),
    "constrained_values": Variant(constrained_values=True),
    "compressed_prefix": Variant(compressed_prefix=True),
    "constrained_prefix": Variant(constrained_values=True, compressed_prefix=True),
    "anchored_prefix": Variant(constrained_values=True, compressed_prefix=True,
                               anchor_strength=0.01),
    "conservative_prefix": Variant(steps=16, constrained_values=True, compressed_prefix=True),
}

# Authored development prompts, not benchmark questions. Only preservation of
# the native teacher distribution is measured; no answer labels select aftermath_kv.models.
PROMPTS = (
    "A library has 18 shelves with 23 books on each shelf. How many books are there? Explain briefly.",
    "A train travels 150 kilometres in 2.5 hours. Find its average speed, including units.",
    "All copper objects in a collection conduct electricity. A particular item is copper. What follows logically?",
    "A fair die is rolled twice. What is the probability that both outcomes are six?",
    "A price rises by 20 percent then falls by 20 percent. Is it back to the original price? Explain.",
    "Solve 3x + 7 = 28. Show the main steps.",
    "Explain why a large steel ship can float while a small solid steel ball usually sinks.",
    "In photosynthesis, what are the roles of sunlight and carbon dioxide? Answer concisely.",
    "Classify the sentence 'The parcel arrived two days late' as positive, neutral, or negative. Give one word.",
    "Rewrite 'She don't have no tickets' in standard English without changing the intended meaning.",
    "Context: Mira keeps the brass key in a blue drawer. The red drawer holds receipts. Where is the key?",
    "Summarize in one sentence: A town introduced more buses. Traffic fell, but residents requested better evening service.",
    "Which is a mammal: a trout, a dolphin, a sparrow, or a lizard? Explain your choice.",
    "What is the difference between correlation and causation? Give a short example.",
    "Put these events in chronological order: harvest, sow seeds, germination. Return only the ordered list.",
    "A program loops over 12 rows and, for each row, 7 columns. How many times does the inner body execute?",
)


def constrain_values(attention, original_output) -> None:
    """Train compact V factors through a frozen copy of the native W_O."""
    attention.unfolded_value_output = UnfoldedValueOutput(
        attention.v_proj, copy.deepcopy(original_output).requires_grad_(False),
        num_query_heads=attention.num_heads, kv_repeats=attention.num_key_value_groups,
        head_dim=attention.head_dim,
    )


def fold_values(attention) -> None:
    wrapper = attention.unfolded_value_output
    if wrapper is None:
        return
    fuse_value_projection(attention, wrapper.original, attention.v_proj)
    attention.unfolded_value_output = None


@torch.no_grad()
def propagate(layer, inputs, rotary, device, batch_size=4):
    output = torch.empty(inputs.shape, dtype=torch.bfloat16)
    layer.to(device=device, dtype=torch.bfloat16).eval()
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size].to(device=device, dtype=torch.bfloat16)
        output[start : start + len(batch)].copy_(_forward(layer, batch, rotary))
    return output


def build(args: argparse.Namespace) -> None:
    from aftermath_kv.data.calibration import get_loaders

    variant = VARIANTS[args.variant]
    if args.smoke:
        variant = Variant(**{**asdict(variant), "steps": min(variant.steps, 2)})
    model, config, device, rotary = _load(args)
    state = Path(args.calibration_state)
    rank_path = getattr(args, "rank_config", None) or state / f"palu_config_target_{args.ratio}.json"
    payload = load_palu_config(rank_path)
    saved = None
    if args.base_artifact:
        baseline = load_palu_config(args.base_artifact)
        if baseline["layers"] != payload["layers"]:
            raise ValueError("Initialization artifact does not match the fixed Fisher ranks")
        saved = torch.load(Path(args.base_artifact) / "phi3_attention_state.pt",
                           map_location="cpu", weights_only=True, mmap=True)
    if getattr(args, "update_tokens", None):
        tokens = torch.load(args.update_tokens, map_location="cpu", weights_only=True)
        if tokens.shape != (args.samples, args.sequence_length) or tokens.dtype != torch.long:
            raise ValueError("Update token cache must exactly match the declared token budget")
        loader = [(sample[None], None) for sample in tokens]
    else:
        loader, _ = get_loaders(
            "wikitext2", nsamples=args.samples, seqlen=args.sequence_length, seed=args.seed + 10000,
            model=args.model, cache_dir=args.cache_dir, revision=args.revision,
        )
    teacher_inputs, mask, positions = _capture_first_layer_inputs(
        model, loader, num_samples=args.samples, device=device,
    )
    student_inputs = teacher_inputs
    rows = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(config.num_hidden_layers):
        source = model.model.layers[index]
        references = torch.empty(teacher_inputs.shape, dtype=torch.float32)
        source.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            for j, sample in enumerate(teacher_inputs):
                references[j].copy_(_forward(source, sample[None].to(device).float(), rotary)[0])
        source.to(device="cpu", dtype=torch.bfloat16)
        target = copy.deepcopy(source)
        if saved is None:
            covariance = torch.load(state / "covariance" / f"layer_{index}.pt", weights_only=True)
            target.self_attn = _attention(source, config, index, payload["layers"][index], covariance, device)
            del covariance
        else:
            target.self_attn = Phi3PaluAttention(config, index, payload["layers"][index]).to(torch.bfloat16)
            target.self_attn.load_state_dict(saved[index])
        initial_attention = {key: value.detach().clone() for key, value in target.self_attn.state_dict().items()}
        if variant.constrained_values:
            constrain_values(target.self_attn, source.self_attn.o_proj)
        target.to(device=device, dtype=torch.float32).eval()
        train_inputs = student_inputs if variant.compressed_prefix else teacher_inputs
        if variant.steps:
            row = refine_layer(
                target, train_inputs, references, mask, positions, device=device,
                layer_index=index, seed=args.seed, steps=variant.steps,
                learning_rate=variant.learning_rate, batch_size=4, weight_decay=0,
                gradient_clip=variant.gradient_clip, loss_kind=variant.loss,
                output_lr_scale=variant.output_lr_scale,
                train_value_factors=variant.constrained_values, anchor_strength=variant.anchor_strength,
                train_scope=getattr(args, "train_scope", "all"),
            )
            if row["accepted"]:
                fold_values(target.self_attn)
            else:
                # Preserve exactly the initialized folded BF16 checkpoint when
                # rollback fires, including its original folding rounding.
                target.self_attn = Phi3PaluAttention(config, index, payload["layers"][index]).to(torch.bfloat16)
                target.self_attn.load_state_dict(initial_attention)
            rows.append(row)
            append_jsonl(args.output_dir / "refinement.jsonl", row)
            print(f"{args.variant} layer {index}: {row['initial_loss']:.6g} -> "
                  f"{row['final_loss']:.6g}; accepted={row['accepted']}", flush=True)
        if variant.compressed_prefix:
            student_inputs = propagate(target, student_inputs, rotary, device)
        teacher_inputs = references
        model.model.layers[index] = target.to(device="cpu", dtype=torch.bfloat16).requires_grad_(False)
        if not variant.steps:
            print(f"Initialized PALU layer {index + 1}/{config.num_hidden_layers}", flush=True)
        del source, target, initial_attention, train_inputs, sample
        if device.type == "cuda":
            torch.cuda.empty_cache()
    payload["decoder_finetune"] = {"variant": args.variant, **asdict(variant),
                                   "train_scope": getattr(args, "train_scope", "all"),
                                   "update_tokens": str(getattr(args, "update_tokens", None)),
                                   "update_samples": args.samples, "update_length": args.sequence_length,
                                   "accepted_layers": sum(row["accepted"] for row in rows)}
    payload["build_mode"] = "phi_controlled_recovery"
    config.save_pretrained(args.output_dir)
    torch.save(attention_states(model), args.output_dir / "phi3_attention_state.pt")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, cache_dir=args.cache_dir)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "palu_config.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_artifact_manifest(args.output_dir, artifact_type="compressed_model", method_id="palu",
                            model_id=args.model, model_revision=args.revision, method_config=payload)


def topk_reference(logits: torch.Tensor, k: int = 64) -> dict[str, torch.Tensor]:
    logprobs = logits.float().log_softmax(-1)
    top, indices = logprobs.topk(min(k, logits.shape[-1] - 1), dim=-1)
    tail = (1 - top.exp().sum(-1)).clamp_min(1e-8)
    return {"indices": indices.cpu(), "logprobs": top.cpu(), "tail": tail.cpu()}


def distribution_metrics(logits: torch.Tensor, reference: dict) -> dict[str, float]:
    logprobs = logits.float().log_softmax(-1)
    indices = reference["indices"].to(logits.device)
    teacher_top = reference["logprobs"].to(logits.device)
    teacher_tail = reference["tail"].to(logits.device)
    selected = logprobs.gather(-1, indices)
    student_tail = (1 - selected.exp().sum(-1)).clamp_min(1e-8)
    kl = (teacher_top.exp() * (teacher_top - selected)).sum(-1)
    kl += teacher_tail * (teacher_tail.log() - student_tail.log())
    return {"kl_sum": float(kl.clamp_min(0).sum()), "tokens": len(logits),
            "top1_matches": int((logits.argmax(-1) == indices[:, 0]).sum())}


def _eval_model(args, artifact: Path | None):
    config = AutoConfig.from_pretrained(args.model, revision=args.revision,
                                       cache_dir=args.cache_dir, attn_implementation="sdpa")
    if artifact is None:
        return AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, cache_dir=args.cache_dir, config=config,
            dtype=torch.bfloat16, device_map="auto", max_memory={0: "27GiB", "cpu": "64GiB"},
        ).eval()
    return load_palu_model(str(artifact), config=config, palu_config=load_palu_config(artifact),
                           dtype=torch.bfloat16, device_map="auto", max_memory={0: "24GiB", "cpu": "64GiB"},
                           cache_dir=args.cache_dir).eval()


@torch.no_grad()
def prepare(args: argparse.Namespace) -> None:
    torch.set_num_threads(8)
    torch.manual_seed(81021)
    model = _eval_model(args, None)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, cache_dir=args.cache_dir)
    dataset = load_wikitext_dataset("wikitext-2-raw-v1", split="validation",
                                   cache_dir=str(Path(args.cache_dir).parent / "datasets"))
    encoded = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids
    samples = nonoverlapping_windows(encoded, 2 if args.smoke else getattr(args, "validation_samples", 8),
                                     128 if args.smoke else 2048, 81021)
    cases = [{"group": "wiki_validation", "tokens": sample[None], "start": 0} for sample in samples]
    device = model.get_input_embeddings().weight.device
    prompts = ([{"group": "instruction_continuations", "prompt": prompt}
                for prompt in (PROMPTS[:2] if args.smoke else PROMPTS)])
    if getattr(args, "prompts_file", None):
        prompts = json.loads(args.prompts_file.read_text())
        if args.smoke:
            prompts = list({entry["group"]: entry for entry in prompts}.values())
    for entry in prompts:
        prompt = entry["prompt"]
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                            add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True)["input_ids"]
        generated = model.generate(ids.to(device), attention_mask=torch.ones_like(ids, device=device),
                                   max_new_tokens=16 if args.smoke else 64,
                                   do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
        cases.append({"group": entry["group"], "tokens": generated.cpu(), "start": ids.shape[1] - 1})
        print(f"Generated teacher continuation {len(cases) - len(samples)}/{len(prompts)}", flush=True)
    for index, case in enumerate(cases):
        ids = case["tokens"].to(device)
        logits = model(ids, use_cache=False).logits[0, case["start"] : -1]
        case["reference"] = topk_reference(logits)
        case["reference_nll_sum"] = float(torch.nn.functional.cross_entropy(
            logits.float(), ids[0, case["start"] + 1 :], reduction="sum",
        ))
        if not math.isfinite(case["reference_nll_sum"]) or not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite native teacher development target")
        print(f"Prepared teacher probe {index + 1}/{len(cases)} ({case['group']})", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cases, args.output_dir / "teacher_probes.pt")
    (args.output_dir / "probe_manifest.json").write_text(json.dumps({
        "model": args.model, "revision": args.revision, "wiki_split": "validation", "seed": 81021,
        "instruction_prompts": prompts, "validation_samples": len(samples),
        "teacher_max_new_tokens": 16 if args.smoke else 64,
        "metric": "top-64 plus aggregated-tail KL (lower bound on full-vocabulary KL)",
        "benchmark_test_data": False,
    }, indent=2) + "\n")


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    torch.set_num_threads(8)
    model = _eval_model(args, args.base_artifact)
    device = model.get_input_embeddings().weight.device
    cases = torch.load(args.probes / "teacher_probes.pt", map_location="cpu", weights_only=True)
    groups = {}
    for index, case in enumerate(cases):
        ids = case["tokens"].to(device)
        logits = model(ids, use_cache=False).logits[0, case["start"] : -1]
        metric = distribution_metrics(logits, case["reference"])
        nll = float(torch.nn.functional.cross_entropy(
            logits.float(), ids[0, case["start"] + 1 :], reduction="sum",
        ))
        group = groups.setdefault(case["group"], {"kl_sum": 0, "tokens": 0, "top1_matches": 0,
                                                   "nll_sum": 0, "reference_nll_sum": 0})
        for key, value in metric.items():
            group[key] += value
        group["nll_sum"] += nll
        group["reference_nll_sum"] += case["reference_nll_sum"]
        print(f"Evaluated probe {index + 1}/{len(cases)}", flush=True)
    results = {}
    for name, sums in groups.items():
        results[name] = {"tokens": sums["tokens"], "kl": sums["kl_sum"] / sums["tokens"],
                         "top1_agreement": sums["top1_matches"] / sums["tokens"],
                         "nll": sums["nll_sum"] / sums["tokens"],
                         "teacher_nll": sums["reference_nll_sum"] / sums["tokens"]}
    if any(not math.isfinite(value) for group in results.values() for value in group.values()):
        raise FloatingPointError("Non-finite development score")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "development.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "prepare", "evaluate"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ratio", type=float, default=0.7)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--calibration-state", type=Path)
    parser.add_argument("--update-tokens", type=Path)
    parser.add_argument("--train-scope", choices=("all", "key", "encoders"), default="all")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--validation-samples", type=int, default=8)
    parser.add_argument("--rank-config", type=Path, help="Explicit matched-budget allocation; otherwise use cached Fisher ranks")
    parser.add_argument("--base-artifact", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="old_recipe")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "build":
        if args.calibration_state is None:
            parser.error("build requires --calibration-state")
        build(args)
    elif args.stage == "prepare":
        prepare(args)
    else:
        if args.probes is None:
            parser.error("evaluate requires --probes")
        evaluate(args)


if __name__ == "__main__":
    main()
