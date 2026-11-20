"""Local Qwen PALU cached/uncached attention audit on identical hidden states."""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import types
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.models.modeling_llama_palu import PaluDynamicCache
from aftermath_kv.research.inference_decode_diagnostic import metrics
from aftermath_kv.runtime.loading import load_palu_model


@torch.inference_mode()
def isolated_attention(module, hidden: torch.Tensor, config) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare full and split forwards without inherited hidden-state differences."""
    positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
    full = module(hidden_states=hidden, position_ids=positions, attention_mask=None)[0][:, -1]
    cache = PaluDynamicCache(config=config)
    module(
        hidden_states=hidden[:, :-1],
        position_ids=positions[:, :-1],
        past_key_value=cache,
        use_cache=True,
        attention_mask=None,
    )
    cached = module(
        hidden_states=hidden[:, -1:],
        position_ids=positions[:, -1:],
        past_key_value=cache,
        use_cache=True,
        attention_mask=None,
    )[0][:, -1]
    return full, cached


@torch.inference_mode()
def kernel_attention(module, hidden: torch.Tensor) -> dict[str, torch.Tensor | tuple]:
    """Use identical projected cache/query tensors for both independent kernels."""
    from palu_vllm.kernels import paged_attention as triton_attention
    from palu_vllm.reference import paged_attention as reference_attention
    from palu_vllm.reference import write_cache

    from aftermath_kv.models.modeling_qwen3_palu import _apply_rope

    length = hidden.shape[1]
    keys = module.k_proj.project(hidden)[0]
    values = module.v_proj.project(hidden)[0]
    query = module.q_norm(module.q_proj(hidden).view(1, length, module.num_heads, module.head_dim))
    query = query[:, -1:].transpose(1, 2)
    position = torch.tensor([[length - 1]], device=hidden.device)
    cos, sin = module.rotary_emb(query, position)
    query = (
        _apply_rope(query, cos, sin).transpose(1, 2).reshape(1, module.num_heads, module.head_dim)
    )
    pages = (length + 15) // 16
    cache = hidden.new_zeros(
        (pages, 1, 16, keys.shape[1] * keys.shape[2] + values.shape[1] * values.shape[2])
    )
    write_cache(cache, keys, values, torch.arange(length, device=hidden.device))
    table = torch.arange(pages, device=hidden.device, dtype=torch.int32).unsqueeze(0)
    starts = torch.tensor([0, 1], device=hidden.device, dtype=torch.int32)
    lengths = torch.tensor([length], device=hidden.device, dtype=torch.int32)
    kwargs = dict(
        kv_heads=module.num_key_value_heads,
        groups_v=module.v_proj.num_groups,
        rank_v=module.v_proj.latent_rank,
        norm_weight=module.k_norm.weight,
        bias=module.k_proj.bias,
        eps=module.config.rms_norm_eps,
        rope_scaling=float(module.rotary_emb.attention_scaling),
    )
    positional = (
        query,
        cache,
        table,
        starts,
        lengths,
        module.k_proj.up,
        module.rotary_emb.inv_freq.float(),
    )
    reference = reference_attention(*positional, **kwargs)
    triton = triton_attention(*positional, **kwargs, max_query_len=1)
    unsplit = triton_attention(*positional, **kwargs, max_query_len=1, decode_splits=1)
    return {
        "triton_vs_reference_latent": (triton, reference),
        "unsplit_triton_vs_reference_latent": (unsplit, reference),
        "reference_output": module.o_proj(reference.flatten(1)),
        "triton_output": module.o_proj(triton.flatten(1)),
    }


@torch.inference_mode()
def diagnose(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "layer_diagnostic.json"
    if report_path.exists():
        raise FileExistsError("Choose a fresh output directory")
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    if config.model_type != "qwen3":
        raise ValueError("This targeted diagnostic currently supports Qwen3 PALU only")
    if args.native_baseline:
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint,
            dtype=torch.float16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
    else:
        model = load_palu_model(
            str(args.checkpoint),
            config=config,
            palu_config=load_palu_config(args.checkpoint),
            dtype="auto",
            attn_implementation="sdpa",
        ).eval()
    if args.model_dtype == "float32":
        model.float()
    elif args.model_dtype == "mlp_float32":
        for layer in model.model.layers:
            layer.mlp.float()
            original = layer.mlp.forward

            def mixed_mlp(this, hidden, forward=original):
                return forward(hidden.float()).to(hidden.dtype)

            layer.mlp.forward = types.MethodType(mixed_mlp, layer.mlp)
    elif args.model_dtype == "attention_float32_cache16":
        import aftermath_kv.models.modeling_qwen3_palu as qwen_palu

        original_attention = qwen_palu.attention_forward

        def mixed_attention(query, key, value, **kwargs):
            return original_attention(query, key, value.to(query.dtype), **kwargs)

        qwen_palu.attention_forward = mixed_attention
        for layer in model.model.layers:
            attention = layer.self_attn.float()
            original_forward = attention.forward

            def mixed_forward(this, hidden_states, forward=original_forward, **kwargs):
                output = forward(hidden_states.float(), **kwargs)
                return (output[0].to(hidden_states.dtype), *output[1:])

            attention.forward = types.MethodType(mixed_forward, attention)
            for projection in (attention.k_proj, attention.v_proj):
                original_project = projection.project
                original_reconstruct = projection.reconstruct

                def compact_project(this, hidden, forward=original_project):
                    return forward(hidden).half()

                def high_precision_reconstruct(this, latent, forward=original_reconstruct):
                    return forward(latent.float())

                projection.project = types.MethodType(compact_project, projection)
                projection.reconstruct = types.MethodType(high_precision_reconstruct, projection)
    # Stage whole layers: leaf-level offload misses factors read by reconstruct().
    model.model.embed_tokens.to("cuda")
    model.model.norm.to("cuda")
    model.lm_head.to("cuda")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cuda")

    def stage_layer(module, args):
        module.to("cuda")

    def release_layer(module, args, output):
        module.to("cpu")

    staging_handles = []
    for layer in model.model.layers:
        staging_handles.append(layer.register_forward_pre_hook(stage_layer))
        staging_handles.append(layer.register_forward_hook(release_layer))
    cases = torch.load(args.engine_logits, map_location="cpu", weights_only=True)
    if args.prompt_file:
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        tokens = tokenizer.encode(args.prompt_file.read_text(), add_special_tokens=False)
        if len(tokens) < max(len(case["prompt_ids"]) for case in cases):
            raise ValueError("Alternative text is shorter than the saved prompt lengths")
        cases = [{**case, "prompt_ids": tokens[: len(case["prompt_ids"])]} for case in cases]
    rows = []
    report = {
        "status": "running",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "model_dtype": args.model_dtype,
        "prompt_file": str(args.prompt_file) if args.prompt_file else None,
        "native_baseline": args.native_baseline,
        "device": torch.cuda.get_device_name(),
        "placement": "GPU embedding/norm/lm_head; one decoder layer on GPU at a time",
        "cases": [],
        "note": "FP32 isolation uses the same stored checkpoint weights "
        "cast to FP32; it does not restore pre-export factors.",
    }
    for case_index, step in args.probes:
        case = cases[case_index]
        if step < 1 or step >= len(case["generated_ids"]):
            raise ValueError("Probe must be a saved decode step >= 1")
        ids = case["prompt_ids"] + case["generated_ids"][:step]
        tokens = torch.tensor([ids], device="cuda")
        inputs, full_outputs, cached_inputs, cached_outputs = {}, {}, {}, {}
        capture_mode = ["full"]
        handles = []
        for layer_index, layer in enumerate(model.model.layers):

            def before(
                module,
                positional,
                kwargs,
                index=layer_index,
                mode=capture_mode,
                full_inputs=inputs,
                decode_inputs=cached_inputs,
            ):
                hidden = kwargs.get("hidden_states")
                if hidden is None:
                    hidden = positional[0]
                if mode[0] == "full":
                    full_inputs[index] = hidden.detach().cpu()
                elif mode[0] == "decode":
                    decode_inputs[index] = hidden[:, -1].detach().cpu()

            def after(
                module,
                positional,
                output,
                index=layer_index,
                mode=capture_mode,
                full=full_outputs,
                decode=cached_outputs,
            ):
                if mode[0] in {"full", "decode"}:
                    destination = full if mode[0] == "full" else decode
                    destination[index] = output[0][:, -1].detach().cpu()

            handles.extend(
                (
                    layer.self_attn.register_forward_pre_hook(before, with_kwargs=True),
                    layer.self_attn.register_forward_hook(after),
                )
            )
        try:
            full_logits = model(tokens, use_cache=False).logits[0, -1].float().cpu()
            capture_mode[0] = "prefix"
            prefix = model(tokens[:, :-1], use_cache=True)
            cache = prefix.past_key_values
            del prefix
            capture_mode[0] = "decode"
            cached_logits = (
                model(tokens[:, -1:], past_key_values=cache, use_cache=True)
                .logits[0, -1]
                .float()
                .cpu()
            )
            del cache
        finally:
            for handle in handles:
                handle.remove()
        report["cases"].append(
            {
                "case": case_index,
                "step": step,
                "prefix_length": len(ids),
                "cached_vs_uncached_logits": metrics(cached_logits, full_logits),
            }
        )
        for index, layer in enumerate(model.model.layers):
            common = {"case": case_index, "step": step, "prefix_length": len(ids), "layer": index}
            for comparison, actual, expected in (
                ("propagated_attention_input", cached_inputs[index], inputs[index][:, -1]),
                ("propagated_attention_output", cached_outputs[index], full_outputs[index]),
            ):
                rows.append({**common, "comparison": comparison, **metrics(actual, expected)})
            if args.native_baseline or args.model_dtype == "attention_float32_cache16":
                continue
            hidden = inputs[index].to("cuda")
            from accelerate.hooks import remove_hook_from_module

            fp16 = copy.deepcopy(layer.self_attn)
            remove_hook_from_module(fp16, recurse=True)
            fp16.to("cuda")
            full, cached = isolated_attention(fp16, hidden, config)
            rows.append(
                {
                    **common,
                    "comparison": f"same_input_{args.model_dtype}_attention",
                    **metrics(cached, full),
                }
            )
            if index in args.kernel_layers:
                kernels = kernel_attention(fp16, hidden)
                for comparison in (
                    "triton_vs_reference_latent",
                    "unsplit_triton_vs_reference_latent",
                ):
                    actual, expected = kernels[comparison]
                    rows.append({**common, "comparison": comparison, **metrics(actual, expected)})
                for name in ("reference", "triton"):
                    rows.append(
                        {
                            **common,
                            "comparison": f"{name}_vs_hf_full_attention",
                            **metrics(kernels[f"{name}_output"], full),
                        }
                    )
                del kernels
            del full, cached
            # Only one attention layer is duplicated at a time, not the 8B model.
            fp32 = fp16.float()
            full, cached = isolated_attention(fp32, hidden.float(), config)
            rows.append(
                {**common, "comparison": "same_input_fp32_attention", **metrics(cached, full)}
            )
            del fp16, fp32, full, cached, hidden
        gc.collect()
        torch.cuda.empty_cache()
        with (args.output / "per_layer.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Finished case {case_index}, step {step}, prefix {len(ids)}", flush=True)
    report["status"] = "complete"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    for handle in staging_handles:
        handle.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--engine-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probes", nargs="+", default=["0:4", "1:1"])
    parser.add_argument(
        "--model-dtype",
        choices=["float16", "float32", "mlp_float32", "attention_float32_cache16"],
        default="float16",
    )
    parser.add_argument("--kernel-layers", nargs="*", type=int, default=[])
    parser.add_argument("--native-baseline", action="store_true")
    parser.add_argument(
        "--prompt-file", type=Path, help="Alternative text for cached/uncached controls only"
    )
    args = parser.parse_args()
    args.probes = [tuple(map(int, value.split(":"))) for value in args.probes]
    diagnose(args)


if __name__ == "__main__":
    main()
