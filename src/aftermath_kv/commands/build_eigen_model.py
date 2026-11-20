"""
Build and save a fixed-rank EigenAttention model from pre-extracted SVD bases.

This avoids rerunning the EigenAttention decomposition loop when we already have
full per-layer bases stored on disk (from aftermath_kv.reporting.extract_svd_bases).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import aftermath_kv.utils as utils
from aftermath_kv.models.attention_layout import projection_views
from aftermath_kv.runtime.loading import attention_head_dim


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a fixed-rank EigenAttention model from extracted bases"
    )
    parser.add_argument("--model", type=str, required=True, help="Original model path")
    parser.add_argument("--revision", type=str, default=None, help="Pinned Hugging Face revision")
    parser.add_argument("--net", type=str, default=None, help="Short model name for logging")
    parser.add_argument("--bases_dir", type=str, required=True, help="Directory with extracted eigen bases")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save the compressed model")
    parser.add_argument("--cache_dir", type=str, default="./HF_cache")
    parser.add_argument("--output_dir", type=str, default="log")
    parser.add_argument(
        "--num_layers",
        type=int,
        default=32,
        help="Number of layers. If left at the legacy default 32, the value will be inferred from the model config.",
    )
    parser.add_argument("--rank_k", type=int, required=True, help="Fixed total key rank for every layer")
    parser.add_argument("--rank_v", type=int, required=True, help="Fixed total value rank for every layer")
    parser.add_argument("--seed", type=int, default=2)
    return parser.parse_args(argv)


def build_low_rank_config_uniform(rank_k, rank_v, num_layers, logger):
    logger.info(f"Uniform EigenAttention ranks: rank_k={rank_k}, rank_v={rank_v} for all {num_layers} layers")
    return [[rank_k, rank_v] for _ in range(num_layers)]


def save_eigen_model(model_path, bases_dir, low_rank_config, save_dir, cache_dir, logger, revision=None):
    logger.info(f"Building EigenAttention model with config: {low_rank_config}")
    logger.info("Building model on CPU from saved eigen bases")

    original_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=(torch.bfloat16 if "phi" in model_path.lower() else torch.float16),
        device_map="cpu",
        cache_dir=cache_dir,
        revision=revision,
    )

    config = AutoConfig.from_pretrained(
        model_path,
        attn_implementation="eager",
        cache_dir=cache_dir,
        revision=revision,
    )

    storage_dtype = torch.bfloat16 if config.model_type == "phi3" else torch.float16

    from aftermath_kv.runtime.loading import load_low_rank_model

    model = load_low_rank_model(
        model_path,
        config=config,
        rank_config=low_rank_config,
        device_map="cpu",
        torch_dtype=storage_dtype,
        cache_dir=cache_dir,
        revision=revision,
    )

    layers = model.model.layers
    orig_layers = original_model.model.layers
    bias = bool(getattr(config, "attention_bias", False))

    num_key_value_heads = config.num_key_value_heads
    num_attention_heads = config.num_attention_heads
    num_key_value_groups = num_attention_heads // num_key_value_heads
    head_dim = attention_head_dim(config)
    full_rank = head_dim * num_key_value_heads

    logger.info(
        f"Model config: num_kv_heads={num_key_value_heads}, num_attn_heads={num_attention_heads}, "
        f"groups={num_key_value_groups}, head_dim={head_dim}"
    )
    logger.info(f"Full rank (no compression): {full_rank}")

    identity_k_count = 0
    identity_v_count = 0

    for i in range(len(layers)):
        rank_k, rank_v = low_rank_config[i]
        orig_layer = orig_layers[i]

        source_views = projection_views(orig_layer.self_attn)
        org_weight_k = source_views.k_weight.data.cpu().to(storage_dtype)
        org_bias_k = source_views.k_bias.data.cpu().to(storage_dtype) if source_views.k_bias is not None else None
        org_weight_v = source_views.v_weight.data.cpu().to(storage_dtype)
        org_bias_v = source_views.v_bias.data.cpu().to(storage_dtype) if source_views.v_bias is not None else None
        org_weight_out = orig_layer.self_attn.o_proj.weight.data.cpu().to(storage_dtype)
        org_bias_out = orig_layer.self_attn.o_proj.bias.data.cpu().to(storage_dtype) if bias else None

        k_per_head = rank_k // num_key_value_heads
        v_per_head = rank_v // num_key_value_heads

        if rank_k == full_rank:
            identity_k_count += 1
            layers[i].self_attn.k_proj_low.weight.data = org_weight_k.clone()
            if bias and org_bias_k is not None:
                layers[i].self_attn.k_proj_low.bias.data = org_bias_k.clone()
            layers[i].self_attn.k_proj_up.weight.data = torch.eye(
                head_dim, dtype=storage_dtype, device="cpu"
            )
        else:
            basis_k_path = Path(bases_dir) / f"layer_{i}" / "KEYS" / "basis_kq_full.pt"
            if not basis_k_path.exists():
                raise FileNotFoundError(f"Missing key basis for layer {i}: {basis_k_path}")
            basis_kq = torch.load(basis_k_path, map_location="cpu", weights_only=True).to(storage_dtype)
            u_k = basis_kq[:, :k_per_head]

            for h in range(num_key_value_heads):
                layers[i].self_attn.k_proj_low.weight.data[h * k_per_head : (h + 1) * k_per_head, :] = torch.matmul(
                    u_k.t(), org_weight_k[h * head_dim : (h + 1) * head_dim, :]
                )
                if bias and org_bias_k is not None:
                    layers[i].self_attn.k_proj_low.bias.data[h * k_per_head : (h + 1) * k_per_head] = torch.matmul(
                        u_k.t(), org_bias_k[h * head_dim : (h + 1) * head_dim]
                    )
            layers[i].self_attn.k_proj_up.weight.data = u_k.contiguous()

        if rank_v == full_rank:
            identity_v_count += 1
            layers[i].self_attn.v_proj_low.weight.data = org_weight_v.clone()
            if bias and org_bias_v is not None:
                layers[i].self_attn.v_proj_low.bias.data = org_bias_v.clone()
            layers[i].self_attn.o_proj_up.weight.data = org_weight_out.clone()
            if bias and org_bias_out is not None:
                layers[i].self_attn.o_proj_up.bias.data = org_bias_out.clone()
        else:
            basis_v_path = Path(bases_dir) / f"layer_{i}" / "VALUES" / "basis_v_full.pt"
            if not basis_v_path.exists():
                raise FileNotFoundError(f"Missing value basis for layer {i}: {basis_v_path}")
            basis_v = torch.load(basis_v_path, map_location="cpu", weights_only=True).to(storage_dtype)

            for h in range(num_key_value_heads):
                u_v = basis_v[h, :, :v_per_head]
                layers[i].self_attn.v_proj_low.weight.data[h * v_per_head : (h + 1) * v_per_head, :] = torch.matmul(
                    u_v.t(), org_weight_v[h * head_dim : (h + 1) * head_dim, :]
                )
                if bias and org_bias_v is not None:
                    layers[i].self_attn.v_proj_low.bias.data[h * v_per_head : (h + 1) * v_per_head] = torch.matmul(
                        u_v.t(), org_bias_v[h * head_dim : (h + 1) * head_dim]
                    )

            for h in range(num_key_value_heads):
                u_v = basis_v[h, :, :v_per_head]
                for g in range(num_key_value_groups):
                    idx = h * num_key_value_groups + g
                    layers[i].self_attn.o_proj_up.weight.data[:, idx * v_per_head : (idx + 1) * v_per_head] = torch.matmul(
                        org_weight_out[:, head_dim * idx : (idx + 1) * head_dim], u_v
                    )
            if bias and org_bias_out is not None:
                layers[i].self_attn.o_proj_up.bias.data = org_bias_out.clone()

        if (i + 1) % 8 == 0:
            logger.info(f"  Processed {i + 1}/{len(layers)} layers")

    logger.info(f"Layers with identity K projection: {identity_k_count}/{len(layers)}")
    logger.info(f"Layers with identity V projection: {identity_v_count}/{len(layers)}")

    del original_model, orig_layers
    torch.cuda.empty_cache()

    logger.info(f"Saving model to {save_dir}")
    if config.model_type == "phi3":
        from aftermath_kv.models.modeling_phi3_compressed import attention_states

        config.save_pretrained(save_dir)
        torch.save(attention_states(model), Path(save_dir) / "phi3_attention_state.pt")
    else:
        model.save_pretrained(save_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir, revision=revision)
    tokenizer.save_pretrained(save_dir)

    torch.save(low_rank_config, Path(save_dir) / "low_rank_config.pt")
    with open(Path(save_dir) / "low_rank_config.json", "w") as f:
        json.dump(low_rank_config, f, indent=2)

    logger.info(f"EigenAttention model saved to {save_dir}")


def main(argv=None):
    args = parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    logger = utils.create_logger(Path(args.output_dir))
    logger.info(f"Arguments: {args}")

    if args.net is None:
        args.net = args.model.split("/")[-1]

    base_config = AutoConfig.from_pretrained(args.model, cache_dir=args.cache_dir, revision=args.revision)
    config_num_layers = getattr(base_config, "num_hidden_layers", args.num_layers)
    if args.num_layers == 32 and config_num_layers != 32:
        logger.info(
            f"Overriding legacy --num_layers=32 with config value {config_num_layers} "
            f"for model {args.model}"
        )
        args.num_layers = config_num_layers

    full_rank = attention_head_dim(base_config) * base_config.num_key_value_heads

    if args.rank_k % base_config.num_key_value_heads != 0:
        raise ValueError(
            f"rank_k={args.rank_k} must be divisible by num_key_value_heads={base_config.num_key_value_heads}"
        )
    if args.rank_v % base_config.num_key_value_heads != 0:
        raise ValueError(
            f"rank_v={args.rank_v} must be divisible by num_key_value_heads={base_config.num_key_value_heads}"
        )
    if args.rank_k > full_rank or args.rank_v > full_rank:
        raise ValueError(
            f"Requested ranks (rank_k={args.rank_k}, rank_v={args.rank_v}) exceed full rank {full_rank}"
        )

    low_rank_config = build_low_rank_config_uniform(args.rank_k, args.rank_v, args.num_layers, logger)
    save_eigen_model(args.model, args.bases_dir, low_rank_config, args.save_dir, args.cache_dir, logger, revision=args.revision)


if __name__ == "__main__":
    main()
