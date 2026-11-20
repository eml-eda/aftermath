"""Trace actual vLLM execution at selected decode positions, preserving token history."""

from __future__ import annotations

import argparse
import csv
import functools
import json
import subprocess
import types
from pathlib import Path

import torch


def last_token(value: torch.Tensor) -> torch.Tensor:
    return value.detach().reshape(-1, value.shape[-1])[-1].float().cpu().clone()


def hf_rmsnorm_forward(module, hidden, residual=None):
    """Diagnostic Qwen/Llama rounding, including an explicitly rounded residual sum."""
    if residual is not None:
        hidden = hidden + residual
        residual = hidden
    dtype = hidden.dtype
    states = hidden.float()
    states = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + module.variance_epsilon)
    output = module.weight * states.to(dtype)
    return output if residual is None else (output, residual)


def install_hf_norms(model) -> dict:
    """Worker-local diagnostic override, never saved into the checkpoint."""
    from vllm.model_executor.layers.layernorm import RMSNorm

    names = []
    for name, module in model.named_modules():
        if isinstance(module, RMSNorm):
            module.forward = types.MethodType(hf_rmsnorm_forward, module)
            names.append(name)
    if not names:
        raise RuntimeError("No RMSNorm modules found")
    return {"count": len(names), "names": names}


def hf_mlp_forward(module, hidden):
    """Diagnostic separate gate/up GEMMs and unfused SiLU; original stored weights."""
    from torch.nn import functional as F

    if (
        getattr(module.gate_up_proj, "bias", None) is not None
        or getattr(module.down_proj, "bias", None) is not None
    ):
        raise ValueError("HF MLP control supports bias-free projections only")
    gate, up = module.gate_up_proj.weight.chunk(2, dim=0)
    return F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), module.down_proj.weight)


def install_hf_mlps(model) -> dict:
    names = []
    for index, layer in enumerate(model.model.layers):
        layer.mlp.forward = types.MethodType(hf_mlp_forward, layer.mlp)
        names.append(f"model.layers.{index}.mlp")
    return {"count": len(names), "names": names}


def hf_cache_sdpa(owner, query, cache, metadata):
    """Diagnostic materialized-key SDPA on actual cache contents, one request only."""
    from torch.nn import functional as F

    from palu_vllm.reference import rotate

    if metadata.seq_lens.numel() != 1:
        raise ValueError("HF attention control requires one request")
    length = int(metadata.seq_lens[0])
    count = int(metadata.num_actual_tokens)
    times = torch.arange(length, device=query.device)
    pages = metadata.block_table[0, times // cache.shape[2]].long()
    states = cache[pages, 0, times % cache.shape[2]]
    width = owner.groups_k * owner.rank_k
    latents = states[:, :width].reshape(length, owner.groups_k, owner.rank_k)
    keys = torch.einsum("tgr,gdr->tgd", latents, owner.k_proj.up)
    if owner.k_proj.bias is not None:
        keys = keys + owner.k_proj.bias
    keys = keys.reshape(length, owner.kv_heads, owner.dim)
    if owner.k_norm is not None:
        keys = hf_rmsnorm_forward(owner.k_norm, keys)
    keys = rotate(keys, times.unsqueeze(-1), owner.inv_freq, owner.rope_scaling)
    kv = torch.arange(owner.heads, device=query.device) // (owner.heads // owner.kv_heads)
    keys = keys[:, kv].transpose(0, 1).unsqueeze(0).contiguous()
    values = states[:, width:].reshape(length, owner.groups_v, owner.rank_v)
    values = (
        values[:, kv // (owner.kv_heads // owner.groups_v)]
        .transpose(0, 1)
        .unsqueeze(0)
        .contiguous()
    )
    mask = None
    if 1 < count < length:
        mask = times.unsqueeze(0) <= (
            torch.arange(count, device=query.device) + length - count
        ).unsqueeze(1)
    return (
        F.scaled_dot_product_attention(
            query[:count].transpose(0, 1).unsqueeze(0).contiguous(),
            keys,
            values,
            attn_mask=mask,
            is_causal=count == length and count > 1,
            dropout_p=0.0,
            scale=owner.dim**-0.5,
        )
        .squeeze(0)
        .transpose(0, 1)
    )


def install_hf_attention(model, scope: str = "all") -> dict:
    names = []
    for index, layer in enumerate(model.model.layers):
        impl = layer.self_attn.attn.impl
        original = impl.forward

        def wrap(original):
            def forward(
                this,
                attention_layer,
                query,
                key,
                value,
                cache,
                metadata,
                output,
                output_scale=None,
                output_block_scale=None,
            ):
                result = original(
                    attention_layer,
                    query,
                    key,
                    value,
                    cache,
                    metadata,
                    output,
                    output_scale,
                    output_block_scale,
                )
                apply = metadata is not None and (
                    scope == "all"
                    or (scope == "prefill" and metadata.max_query_len > 1)
                    or (scope == "decode" and metadata.max_query_len == 1)
                )
                if apply:
                    typed = (
                        cache.view(query.dtype)
                        if cache.dtype in {torch.int8, torch.uint8}
                        else cache
                    )
                    replacement = hf_cache_sdpa(this.owner, query, typed, metadata)
                    output[: metadata.num_actual_tokens].copy_(replacement)
                return result

            return forward

        impl.forward = types.MethodType(wrap(original), impl)
        names.append(f"model.layers.{index}.self_attn")
    return {"count": len(names), "names": names, "scope": scope}


def attention_controls(owner, query, cache, metadata, actual) -> dict:
    """Use the actual worker query and logical cache, not regenerated projections."""
    from torch.nn import functional as F

    from palu_vllm.reference import paged_attention
    from palu_vllm.reference import rotate
    from palu_vllm.validation import error_metrics

    if query.shape[0] != 1 or metadata.seq_lens.numel() != 1:
        raise ValueError("Operation controls require single-token, single-request decode")
    length = int(metadata.seq_lens[0])
    times = torch.arange(length, device=query.device)
    pages = metadata.block_table[0, times // cache.shape[2]].long()
    states = cache[pages, 0, times % cache.shape[2]]
    width_k = owner.groups_k * owner.rank_k
    latents = states[:, :width_k].reshape(length, owner.groups_k, owner.rank_k)
    keys = torch.einsum("tgr,gdr->tgd", latents, owner.k_proj.up)
    if owner.k_proj.bias is not None:
        keys = keys + owner.k_proj.bias
    keys = keys.reshape(length, owner.kv_heads, owner.dim)
    if owner.k_norm is not None:
        keys = hf_rmsnorm_forward(owner.k_norm, keys)
    keys = rotate(keys, times.unsqueeze(-1), owner.inv_freq, owner.rope_scaling)
    kv_for_query = torch.arange(owner.heads, device=query.device) // (owner.heads // owner.kv_heads)
    dense_keys = keys.contiguous()
    values = states[:, width_k:].reshape(length, owner.groups_v, owner.rank_v)
    values = values[:, kv_for_query // (owner.kv_heads // owner.groups_v)]
    keys = keys[:, kv_for_query]
    sdpa = (
        F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0).contiguous(),
            keys.transpose(0, 1).unsqueeze(0).contiguous(),
            values.transpose(0, 1).unsqueeze(0).contiguous(),
            is_causal=False,
            dropout_p=0.0,
            scale=owner.dim**-0.5,
        )
        .squeeze(0)
        .transpose(0, 1)
    )
    reference = paged_attention(
        query,
        cache,
        metadata.block_table,
        metadata.query_start_loc,
        metadata.seq_lens,
        owner.k_proj.up,
        owner.inv_freq,
        kv_heads=owner.kv_heads,
        groups_v=owner.groups_v,
        rank_v=owner.rank_v,
        norm_weight=owner.k_norm.weight if owner.k_norm is not None else None,
        bias=owner.k_proj.bias,
        eps=owner.eps,
        rope_scaling=owner.rope_scaling,
    )
    metrics = {
        "triton_vs_same_cache_sdpa": error_metrics(actual.flatten(1), sdpa.flatten(1)),
        "triton_vs_same_cache_online": error_metrics(actual.flatten(1), reference.flatten(1)),
        "online_vs_same_cache_sdpa": error_metrics(reference.flatten(1), sdpa.flatten(1)),
    }
    from torch.nn.attention import SDPBackend
    from torch.nn.attention import sdpa_kernel

    from palu_vllm.kernels import paged_decode_gqa

    with sdpa_kernel(SDPBackend.MATH):
        math_output = (
            F.scaled_dot_product_attention(
                query.transpose(0, 1).unsqueeze(0).contiguous(),
                keys.transpose(0, 1).unsqueeze(0).contiguous(),
                values.transpose(0, 1).unsqueeze(0).contiguous(),
                scale=owner.dim**-0.5,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    metrics["math_vs_selected_sdpa"] = error_metrics(math_output.flatten(1), sdpa.flatten(1))
    for materialized in (False, True):
        control = paged_decode_gqa(
            query,
            cache,
            metadata.block_table,
            metadata.query_start_loc,
            metadata.seq_lens,
            owner.k_proj.up,
            owner.inv_freq,
            kv_heads=owner.kv_heads,
            groups_v=owner.groups_v,
            rank_v=owner.rank_v,
            norm_weight=owner.k_norm.weight if owner.k_norm is not None else None,
            bias=owner.k_proj.bias,
            eps=owner.eps,
            rope_scaling=owner.rope_scaling,
            splits=1,
            dense_keys=dense_keys if materialized else None,
            arithmetic="efficient_control",
        )
        metrics[f"efficient_{'dense' if materialized else 'onchip'}_vs_sdpa"] = error_metrics(
            control.flatten(1), sdpa.flatten(1)
        )
    for splits in (1, 16):
        outputs = {}
        for materialized in (False, True):
            candidate = paged_decode_gqa(
                query,
                cache,
                metadata.block_table,
                metadata.query_start_loc,
                metadata.seq_lens,
                owner.k_proj.up,
                owner.inv_freq,
                kv_heads=owner.kv_heads,
                groups_v=owner.groups_v,
                rank_v=owner.rank_v,
                norm_weight=owner.k_norm.weight if owner.k_norm is not None else None,
                bias=owner.k_proj.bias,
                eps=owner.eps,
                rope_scaling=owner.rope_scaling,
                splits=splits,
                dense_keys=dense_keys if materialized else None,
            )
            label = f"gqa_{'dense' if materialized else 'onchip'}_splits{splits}"
            outputs[materialized] = candidate
            for name, expected in (("sdpa", sdpa), ("math", math_output)):
                metrics[f"{label}_vs_{name}"] = error_metrics(
                    candidate.flatten(1), expected.flatten(1)
                )
        metrics[f"gqa_onchip_vs_dense_splits{splits}"] = error_metrics(
            outputs[False].flatten(1), outputs[True].flatten(1)
        )
    return metrics


def install_trace(
    model, position: int, operation_controls: bool = False, cache_controls: bool = False
) -> None:
    """Called inside the worker, after profiling; one request and eager mode only."""
    model._palu_layer_trace = {}
    model._palu_trace_handles = []
    model._palu_trace_restorations = []
    model._palu_operation_controls = []
    model._palu_cache_records = {}
    history = {}
    active = {"enabled": False}

    def before(layer, inputs):
        positions = inputs[0]
        matches = (positions.reshape(-1) == position).nonzero().flatten()
        active["enabled"] = matches.numel() == 1
        active["row"] = int(matches[0]) if matches.numel() else 0

    def capture(index, stage):
        def hook(module, inputs, result):
            if active["enabled"]:
                if stage == "layer_output":
                    # vLLM defers the residual addition to the next fused norm.
                    hidden, residual = result
                    value = hidden if residual is None else hidden + residual
                else:
                    value = result[0] if isinstance(result, tuple) else result
                model._palu_layer_trace[f"{index}:{stage}"] = (
                    value.detach().reshape(-1, value.shape[-1])[active["row"]].float().cpu().clone()
                )

        return hook

    def latent_input(index):
        def hook(module, inputs):
            if active["enabled"]:
                value = inputs[0]
                model._palu_layer_trace[f"{index}:attention_latent"] = (
                    value.detach().reshape(-1, value.shape[-1])[active["row"]]
                    .float().cpu().clone()
                )
        return hook

    for index, layer in enumerate(model.model.layers):
        model._palu_trace_handles.append(layer.register_forward_pre_hook(before))
        for stage, module in (
            ("normalized_input", layer.input_layernorm),
            ("attention_output", layer.self_attn),
            ("normalized_mlp_input", layer.post_attention_layernorm),
            ("mlp_output", layer.mlp),
            ("layer_output", layer),
        ):
            model._palu_trace_handles.append(module.register_forward_hook(capture(index, stage)))
        model._palu_trace_handles.append(
            layer.self_attn.q_proj.register_forward_hook(capture(index, "query_raw"))
        )
        if hasattr(layer.self_attn, "o_proj"):
            model._palu_trace_handles.append(
                layer.self_attn.o_proj.register_forward_pre_hook(latent_input(index))
            )
        if cache_controls:

            def projection_history(index, pathway):
                def hook(module, inputs, result):
                    history.setdefault(f"{index}:{pathway}", []).append(
                        result.detach().reshape(-1, result.shape[-1]).cpu().clone()
                    )

                return hook

            for pathway in ("k", "v"):
                model._palu_trace_handles.append(
                    getattr(layer.self_attn, f"{pathway}_proj").down.register_forward_hook(
                        projection_history(index, pathway)
                    )
                )
        if operation_controls or cache_controls:

            def mlp_control(index):
                def hook(mlp, inputs, result):
                    if not active["enabled"]:
                        return
                    from torch.nn import functional as F

                    from palu_vllm.validation import error_metrics

                    weight = mlp.gate_up_proj.weight
                    if getattr(mlp.gate_up_proj, "bias", None) is not None:
                        raise ValueError("MLP control currently supports bias-free projections")
                    gate, up = weight.chunk(2, dim=0)
                    hidden = inputs[0]
                    separate = F.linear(
                        F.silu(F.linear(hidden, gate)) * F.linear(hidden, up),
                        mlp.down_proj.weight,
                    )
                    model._palu_operation_controls.append(
                        {
                            "layer": index,
                            "operation": "native_mlp_vs_separate_hf_mlp",
                            **error_metrics(result[active["row"]], separate[active["row"]]),
                        }
                    )

                return hook

            model._palu_trace_handles.append(layer.mlp.register_forward_hook(mlp_control(index)))
            impl = layer.self_attn.attn.impl
            original = impl.forward

            def backend_control(index, original):
                def forward(
                    this,
                    attention_layer,
                    query,
                    key,
                    value,
                    cache,
                    metadata,
                    output,
                    output_scale=None,
                    output_block_scale=None,
                ):
                    result = original(
                        attention_layer,
                        query,
                        key,
                        value,
                        cache,
                        metadata,
                        output,
                        output_scale,
                        output_block_scale,
                    )
                    if active["enabled"] and metadata is not None:
                        typed = (
                            cache.view(query.dtype)
                            if cache.dtype in {torch.int8, torch.uint8}
                            else cache
                        )
                        if operation_controls:
                            selected = active["row"]
                            probe_metadata = types.SimpleNamespace(
                                block_table=metadata.block_table,
                                query_start_loc=torch.tensor(
                                    [0, 1], device=query.device, dtype=torch.int32
                                ),
                                seq_lens=torch.tensor(
                                    [position + 1], device=query.device, dtype=torch.int32
                                ),
                            )
                            for operation, metrics in attention_controls(
                                this.owner,
                                query[selected : selected + 1],
                                typed,
                                probe_metadata,
                                output[selected : selected + 1],
                            ).items():
                                model._palu_operation_controls.append(
                                    {"layer": index, "operation": operation, **metrics}
                                )
                        if cache_controls:
                            from palu_vllm.validation import error_metrics

                            if metadata.seq_lens.numel() != 1:
                                raise ValueError("Cache controls require a single request")
                            length = int(metadata.seq_lens[0])
                            times = torch.arange(length, device=query.device)
                            pages = metadata.block_table[0, times // typed.shape[2]].long()
                            packed = typed[pages, 0, times % typed.shape[2]].float().cpu()
                            width = this.owner.groups_k * this.owner.rank_k
                            model._palu_cache_records[f"{index}:query_rotated"] = (
                                query[active["row"] : active["row"] + 1]
                                .flatten(1)
                                .float()
                                .cpu()
                                .clone()
                            )
                            for pathway, states in (
                                ("k", packed[:, :width]),
                                ("v", packed[:, width:]),
                            ):
                                model._palu_cache_records[
                                    f"{index}:{'key' if pathway == 'k' else 'value'}_cache"
                                ] = states.clone()
                                projected = torch.cat(history[f"{index}:{pathway}"]).float()
                                if states.shape != projected.shape:
                                    raise RuntimeError(
                                        "Projected history and logical cache shapes differ"
                                    )
                                model._palu_operation_controls.append(
                                    {
                                        "layer": index,
                                        "operation": f"{pathway}_cache_vs_projected_history",
                                        **error_metrics(states, projected),
                                    }
                                )
                    return result

                return forward

            impl.forward = types.MethodType(backend_control(index, original), impl)
            model._palu_trace_restorations.append((impl, original))


def remove_trace(model) -> dict:
    records = model._palu_layer_trace
    for handle in model._palu_trace_handles:
        handle.remove()
    for impl, original in model._palu_trace_restorations:
        impl.forward = original
    operations = model._palu_operation_controls
    cache_records = model._palu_cache_records
    del model._palu_trace_handles
    del model._palu_layer_trace
    del model._palu_trace_restorations
    del model._palu_operation_controls
    del model._palu_cache_records
    return {"records": records, "operations": operations, "cache_records": cache_records}


def run(args) -> None:
    from vllm import SamplingParams

    from palu_vllm.benchmark import build_engine
    from palu_vllm.benchmark import shutdown_engine
    from palu_vllm.benchmark import software_hardware
    from palu_vllm.bundle import verify_bundle
    from palu_vllm.validation import enable_capture
    from palu_vllm.validation import error_metrics

    if args.output.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    if not args.reference_script.is_file() or not args.reference_python.is_file():
        raise FileNotFoundError("Reference script and interpreter must exist before tracing")
    args.output.mkdir(parents=True)
    manifest = verify_bundle(args.checkpoint)
    source = torch.load(args.engine_logits, map_location="cpu", weights_only=True)
    probes = [tuple(map(int, item.split(":"))) for item in args.probes]
    report = {
        "status": "running",
        "environment": software_hardware(),
        "bundle_id": manifest["bundle_id"],
        "backend": args.backend,
        "hf_norms": args.hf_norms,
        "hf_mlps": args.hf_mlps,
        "hf_attention": args.hf_attention,
        "hf_attention_scope": args.hf_attention_scope,
        "operation_controls": args.operation_controls,
        "cache_controls": args.cache_controls,
        "prefill_token": args.prefill_token,
        "cases": [],
        "note": "Layer output reconstructs vLLM's deferred residual addition; normalized inputs are direct captures.",
    }
    report_path = args.output / "sequential_trace.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    engine = None
    cases = []
    try:
        engine = build_engine(
            {
                "model": str(args.checkpoint.resolve()),
                "dtype": manifest["storage_dtype"],
                "max_model_len": max(len(source[c]["prompt_ids"]) + s + 1 for c, s in probes),
                "max_num_seqs": 1,
                "graphs": False,
                "backend": args.backend,
                "numerics": "hf" if args.backend != "triton" else "native",
                "kv_cache_memory_bytes": 1073741824,
                "gpu_memory_utilization": 0.85,
            }
        )
        engine.apply_model(enable_capture)
        if args.hf_norms:
            report["norm_override"] = engine.apply_model(install_hf_norms)[0]
        if args.hf_mlps:
            report["mlp_override"] = engine.apply_model(install_hf_mlps)[0]
        if args.hf_attention:
            report["attention_override"] = engine.apply_model(
                functools.partial(install_hf_attention, scope=args.hf_attention_scope)
            )[0]
        for case_index, step in probes:
            case = source[case_index]
            if step < 0 or step >= len(case["generated_ids"]):
                raise ValueError("Probe outside saved generation")
            length = len(case["prompt_ids"])
            if args.prefill_token is not None and (
                step != 0 or not 0 <= args.prefill_token < length
            ):
                raise ValueError("Prefill token requires step 0 and a valid prompt index")
            engine.apply_model(lambda m: m._palu_validation_logits.clear())
            engine.apply_model(lambda m: m._palu_validation_frames.clear())
            engine.apply_model(
                functools.partial(
                    install_trace,
                    position=args.prefill_token
                    if args.prefill_token is not None
                    else length - 1 + step,
                    operation_controls=args.operation_controls,
                    cache_controls=args.cache_controls,
                )
            )
            result = engine.generate(
                {"prompt_token_ids": case["prompt_ids"]},
                SamplingParams(temperature=0.0, max_tokens=step + 1, ignore_eos=True),
                use_tqdm=False,
            )[0]
            generated = list(result.outputs[0].token_ids)
            # Only prior tokens determine the probed prefix; the sampled token
            # at the probe is an output, not part of its cache history.
            if len(generated) != step + 1 or generated[:step] != case["generated_ids"][:step]:
                raise RuntimeError(
                    "Regeneration changed the saved token history; comparison aborted"
                )
            trace = engine.apply_model(remove_trace)[0]
            records = trace["records"]
            from palu_vllm.validation import align_capture

            logits, chunks = align_capture(
                engine.apply_model(lambda m: m._palu_validation_logits)[0],
                engine.apply_model(lambda m: m._palu_validation_frames)[0],
                length,
                step + 1,
            )
            if chunks != case.get("prefill_chunks", [length]):
                raise RuntimeError("Regeneration changed the saved prefill chunk schedule")
            if logits.shape[0] != step + 1 or not records:
                raise RuntimeError("Missing or misaligned captures")
            cases.append(
                {
                    "case_index": case_index,
                    "probe_step": step,
                    "prompt_ids": case["prompt_ids"],
                    "prefill_chunks": chunks,
                    "generated_ids": generated,
                    "records": records,
                    "operations": trace["operations"],
                    "cache_records": trace["cache_records"],
                    "cache_controls": args.cache_controls,
                    "prefill_token": args.prefill_token,
                    "logits": logits[step],
                }
            )
            report["cases"].append(
                {
                    "case": case_index,
                    "step": step,
                    "history_verified": True,
                    "regenerated_vs_saved_logits": error_metrics(
                        logits[step : step + 1], case["engine_logits"][step : step + 1]
                    ),
                }
            )
            print(f"Engine traced case {case_index}, step {step}", flush=True)
        torch.save(cases, args.output / "engine_trace.pt")
        shutdown_engine(engine)
        engine = None
        subprocess.run(
            [
                str(args.reference_python.expanduser().absolute()),
                str(args.reference_script.resolve()),
                "--checkpoint",
                str(args.checkpoint.resolve()),
                "--request",
                str((args.output / "engine_trace.pt").resolve()),
                "--output",
                str((args.output / "reference_trace.pt").resolve()),
            ],
            check=True,
        )
        refs = torch.load(args.output / "reference_trace.pt", map_location="cpu", weights_only=True)
        rows = []
        for case, ref, summary in zip(cases, refs, report["cases"], strict=True):
            if set(case["records"]) != set(ref["records"]):
                raise RuntimeError("Engine and reference stages differ")
            summary["engine_vs_cached_logits"] = error_metrics(case["logits"], ref["logits"])
            if "uncached_logits" in ref:
                summary["engine_vs_uncached_logits"] = error_metrics(
                    case["logits"], ref["uncached_logits"]
                )
                summary["cached_vs_uncached_logits"] = error_metrics(
                    ref["logits"], ref["uncached_logits"]
                )
                cached, uncached = ref["logits"].double(), ref["uncached_logits"].double()
                summary["minimum_possible_joint_relative_error"] = float(
                    (cached - uncached).norm() / (cached.norm() + uncached.norm()).clamp_min(1e-12)
                )
            for key, value in case["records"].items():
                layer, stage = key.split(":")
                rows.append(
                    {
                        "case": case["case_index"],
                        "step": case["probe_step"],
                        "layer": int(layer),
                        "stage": stage,
                        **error_metrics(value, ref["records"][key]),
                    }
                )
        with (args.output / "per_layer.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        operations = [
            {"case": case["case_index"], "step": case["probe_step"], **row}
            for case in cases
            for row in case["operations"]
        ]
        if args.cache_controls:
            cache_rows = []
            for case, ref in zip(cases, refs, strict=True):
                if set(case["cache_records"]) != set(ref["cache_records"]):
                    raise RuntimeError("Cache capture stages differ")
                for key, actual in case["cache_records"].items():
                    expected = ref["cache_records"][key]
                    if actual.shape != expected.shape:
                        raise RuntimeError(f"Cache/query shape mismatch at {key}")
                    layer, stage = key.split(":")
                    relative = (actual.double() - expected.double()).norm(
                        dim=-1
                    ) / expected.double().norm(dim=-1).clamp_min(1e-12)
                    cache_rows.append(
                        {
                            "case": case["case_index"],
                            "step": case["probe_step"],
                            "layer": int(layer),
                            "stage": stage,
                            "worst_token": int(relative.argmax()),
                            "global_relative_l2": float(
                                (actual.double() - expected.double()).norm()
                                / expected.double().norm().clamp_min(1e-12)
                            ),
                            **error_metrics(actual, expected),
                        }
                    )
            with (args.output / "query_cache_comparison.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(cache_rows[0]))
                writer.writeheader()
                writer.writerows(cache_rows)
        if operations:
            with (args.output / "same_input_operations.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(operations[0]))
                writer.writeheader()
                writer.writerows(operations)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if engine is not None:
            shutdown_engine(engine)
        report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--engine-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--reference-script", type=Path, required=True)
    parser.add_argument("--probes", nargs="+", default=["0:6", "1:47"])
    parser.add_argument(
        "--backend",
        choices=["triton", "sdpa", "triton_decode", "triton_cutlass",
                 "triton_cutlass_zero8", "triton_compatible8", "triton_compatible8_materialized"],
        default="triton",
    )
    parser.add_argument(
        "--hf-norms", action="store_true", help="Diagnostic HF RMSNorm rounding only"
    )
    parser.add_argument("--operation-controls", action="store_true")
    parser.add_argument("--cache-controls", action="store_true")
    parser.add_argument("--prefill-token", type=int)
    parser.add_argument(
        "--hf-attention", action="store_true", help="Diagnostic materialized-key SDPA only"
    )
    parser.add_argument("--hf-attention-scope", choices=["all", "prefill", "decode"], default="all")
    parser.add_argument(
        "--hf-mlps", action="store_true", help="Diagnostic separate HF-style MLP operations"
    )
    run(parser.parse_args())
