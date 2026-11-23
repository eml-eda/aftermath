import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

import aftermath_kv.utils as utils
from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.models.LMClass import LMClass

torch.backends.cudnn.benchmark = True

# Available training methods
METHOD_CHOICES = ["eigen", "learned_qr", "grid_search"]


def _configure_runtime_device(args):
    """Validate the single CUDA device used by training/decomposition."""
    if torch.cuda.is_available():
        available_devices = torch.cuda.device_count()
        if args.device < 0 or args.device >= available_devices:
            raise ValueError(
                f"Invalid CUDA device id {args.device}. Available ids: 0-{available_devices - 1}"
            )

    return args


def get_model_family(net_name: str) -> str:
    """Determine model family from network name."""
    net_lower = net_name.lower()
    if "llama" in net_lower:
        return "llama"
    elif "qwen" in net_lower:
        return "qwen"
    elif "phi-4" in net_lower or "phi4" in net_lower or "phi3" in net_lower:
        return "phi3"
    else:
        raise ValueError(f"Unknown model family for: {net_name}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    
    # Model arguments
    parser.add_argument("--model", type=str, help="model name or model path")
    parser.add_argument("--revision", type=str, default=None, help="Pinned Hugging Face revision")
    parser.add_argument("--net", type=str, default=None, help="Short model name for logging")
    parser.add_argument("--cache_dir", default="./HF_cache", type=str, help="cache dir for datasets and models")
    parser.add_argument(
        "--attn_implementation",
        type=str, required=False, default="eager",
        choices=["eager", "sdpa", "flash_attention_2"],
        help="attention implementation that the model works with",
    )
    
    # Data arguments
    parser.add_argument("--calib_dataset", type=str, default="wikitext2",
        choices=["wikitext2", "c4", "c4-new"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument("--nsamples", type=int, default=128, help="Number of calibration data samples.")
    parser.add_argument("--seqlen", type=int, default=1024, help="Sequence length for the model.")
    parser.add_argument("--seed", type=int, default=2, help="Seed for sampling the calibration data.")
    
    # Device arguments
    parser.add_argument("--device", type=int, default=0)
    
    # Output arguments
    parser.add_argument("--save_dir", default=None, help="path to save the compressed model")
    parser.add_argument("--output_dir", default=None, help="path to save the log file")
    parser.add_argument("--bases_dir", default="decomposed_bases", help="path to save the trained bases")
    
    # Method selection
    parser.add_argument("--method", type=str, default="learned_qr", choices=METHOD_CHOICES,
        help="Training method: 'eigen' (PCA-based), 'learned_qr' (MLP-based), or 'grid_search'")
    
    # Eigen-attention (PCA) specific arguments
    parser.add_argument("--error_budget", type=float, default=0.025,
        help="Error budget for eigen-attention method")
    parser.add_argument("--eigen_profile_report", type=Path,
        help="Save error-selected layer ranks and achieved cache ratio")
    parser.add_argument("--eigen_profile_only", action="store_true",
        help="Measure error-selected ranks without exporting a full model")
    parser.add_argument("--eigen_error_curve_report", type=Path,
        help="Calibration only: measure the complete original spectral-threshold/error curves")
    parser.add_argument("--avg_dim", type=int, default=None,
        help="Average dimension for feature aggregation")
    parser.add_argument("--load_low_rank", action="store_true", 
        help="Load pre-compressed low-rank model")
    
    # LearnedQR method specific arguments
    parser.add_argument("--batch_size_model", type=int, default=1, help="Batch size for model inference")
    parser.add_argument("--batch_size_k", type=int, default=1, help="Batch size for keys training")
    parser.add_argument("--batch_size_v", type=int, default=4, help="Batch size for values training")
    parser.add_argument("--batch_size_grid_search", type=int, default=4, help="Batch size for grid search evaluation")
    parser.add_argument(
        "--grid_search_mode",
        type=str,
        default="teacher_forced",
        choices=["teacher_forced", "progressive", "progressive_target"],
        help=(
            "Grid-search mode. teacher_forced scores every layer on original-model inputs; "
            "progressive selects ranks under --error_budget and feeds compressed outputs forward; "
            "progressive_target selects ranks under a global --target_kv_ratio."
        ),
    )
    parser.add_argument(
        "--target_kv_ratio",
        type=float,
        default=0.55,
        help="Target average KV-cache ratio for grid_search_mode=progressive_target",
    )
    parser.add_argument("--num_epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr_k", type=float, default=5e-3, help="Learning rate for keys training")
    parser.add_argument("--lr_v", type=float, default=1e-3, help="Learning rate for values training")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--factor_parameterization", choices=["mlp_qr", "direct_qr", "stiefel", "direct_square_qr", "pseudoinverse", "untied", "naive_tied"], default="mlp_qr")
    parser.add_argument("--factor_initialization", choices=["random_gaussian", "random_orthogonal", "activation_svd", "weight_svd", "eigen", "covariance_weighted"], default="random_orthogonal")
    parser.add_argument("--factor_regularization", choices=["ridge", "soft_orthogonality", "logdet_scale", "balanced"], default="ridge")
    parser.add_argument("--factor_regularization_weight", type=float, default=1e-3)
    parser.add_argument(
        "--value_head_group_size",
        type=int,
        default=1,
        help="Number of adjacent KV heads that share one learned value factor",
    )
    parser.add_argument("--reconstruction_loss", choices=["relative", "per_token", "layer_normalized", "relative_cosine", "relative_attention_aux"], default="relative")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--metrics_path", default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--early_stopping_patience_k",
        type=int,
        default=5,
        help="Early stopping patience for keys training",
    )
    parser.add_argument(
        "--early_stopping_patience_v",
        type=int,
        default=10,
        help="Early stopping patience for values training",
    )
    parser.add_argument(
        '--rank_k_list',
        type=lambda s: [int(item) for item in s.split(',')],
        default=[920, 816, 712, 608, 512],
        help='List of rank_k values separated by comma (e.g., 920,816,712)'
    )
    parser.add_argument(
        '--rank_v_list',
        type=lambda s: [int(item) for item in s.split(',')],
        default=[920, 816, 712, 608, 512],
        help='List of rank_v values separated by comma (e.g., 920,816,712)'
    )

    # Training arguments
    parser.add_argument("--start_layer", type=int, default=0, help="Starting layer index for training")
    parser.add_argument("--end_layer", type=int, default=32, help="Ending layer index for training")

    args = parser.parse_args()
    if args.eigen_error_curve_report and (args.method != "eigen" or not args.eigen_profile_only):
        parser.error("--eigen_error_curve_report requires --method eigen --eigen_profile_only")
    args = _configure_runtime_device(args)
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    
    # Set HuggingFace environment variables
    datasets_cache = os.path.join(args.cache_dir, "datasets")
    models_cache = os.path.join(args.cache_dir, "hub")
    os.environ["HF_DATASETS_CACHE"] = datasets_cache
    os.environ['HF_HOME'] = args.cache_dir
    os.environ['TRANSFORMERS_CACHE'] = models_cache
    # Online/offline behavior is controlled through standard Hugging Face environment variables.

    if args.net is None:
        args.net = args.model.split('/')[-1]
    
    # Determine model family
    args.model_family = get_model_family(args.net)
    
    # Create output directories
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    output_dir = Path(args.output_dir)
    logger = utils.create_logger(output_dir)
    logger.info(args)
    logger.info(f"Detected model family: {args.model_family}")
    
    # Load model
    lm = LMClass(args)
    lm.seqlen = args.seqlen
    lm.model.eval()
    for param in lm.model.parameters():
        param.requires_grad = False
    
    logger.info(f"Model config: {lm.model.config}")

    # Set execution device information
    lm._device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device {lm.device}")

    # Load calibration dataset
    calibration_identity = {
        "model": args.model,
        "revision": args.revision,
        "tokenizer": getattr(lm.tokenizer, "name_or_path", args.model),
        "family": args.model_family,
        "dataset": args.calib_dataset,
        "nsamples": args.nsamples,
        "sequence_length": lm.seqlen,
        "seed": args.seed,
    }
    identity_json = json.dumps(calibration_identity, sort_keys=True)
    identity_hash = hashlib.sha256(identity_json.encode()).hexdigest()[:20]
    cache_dataloader = os.path.join(args.cache_dir, f"dataloader_{identity_hash}.cache")
    cache_manifest = f"{cache_dataloader}.json"
    
    if os.path.exists(cache_dataloader):
        dataloader = torch.load(cache_dataloader, weights_only=True)
        logger.info(f"Loaded calibration from {cache_dataloader}")
    else:
        dataloader, _ = get_loaders(
            args.calib_dataset,
            nsamples=args.nsamples,
            seed=args.seed,
            model=args.model,
            seqlen=lm.seqlen,
            cache_dir=args.cache_dir,
            revision=args.revision,
        )
        torch.save(dataloader, cache_dataloader)
        Path(cache_manifest).write_text(json.dumps(calibration_identity, indent=2, sort_keys=True) + "\n")

    # Execute selected method
    logger.info(f"=== Starting {args.method.upper()} method for {args.model_family.upper()} ===")
    tick = time.time()
    
    if args.method == "eigen":
        # PCA-based eigen-attention method
        args.eigen_attn_params = {
            "threshold": 1.0,
            "avg_dim_features": args.avg_dim,
            "error_budget": args.error_budget,
        }
        
        if args.load_low_rank:
            logger.info("Loading pre-compressed low-rank model, skipping decomposition.")
        else:
            if args.model_family == "llama":
                from aftermath_kv.decomposition.eigen_attn import eigenattn_llama as eigenattn
            elif args.model_family == "qwen":
                from aftermath_kv.decomposition.eigen_attn import eigenattn_qwen as eigenattn
            elif args.model_family == "phi3":
                from aftermath_kv.decomposition.eigen_attn import eigenattn_phi3 as eigenattn
            eigenattn(lm, args, dataloader, logger)
        
        # Save compressed model
        if args.eigen_profile_report:
            from aftermath_kv.decomposition.eigen_budget import write_profile
            write_profile(lm.model, args.eigen_profile_report, args.error_budget,
                          getattr(args, "eigen_layer_reports", []))
        if not args.eigen_profile_only:
            _save_eigen_model(lm, args, logger)
        
    elif args.method == "learned_qr":
        # LearnedQR MLP-based method (LearnedQR)
        if args.model_family == "llama":
            from aftermath_kv.decomposition.learned_qr import learned_qr_llama as learned_qr
        elif args.model_family == "qwen":
            from aftermath_kv.decomposition.learned_qr import learned_qr_qwen as learned_qr
        elif args.model_family == "phi3":
            from aftermath_kv.decomposition.learned_qr import learned_qr_phi3 as learned_qr
        
        learned_qr(lm, args, dataloader, logger)
        
        logger.info("=" * 70)
        logger.info("LearnedQR training complete.")
        logger.info(f"Bases saved to: {args.bases_dir}")
        logger.info("=" * 70)
        
    elif args.method == "grid_search":
        # Grid search for error budget analysis
        if args.model_family == "llama":
            from aftermath_kv.decomposition.grid_search import grid_search_llama as grid_search
        elif args.model_family == "qwen":
            from aftermath_kv.decomposition.grid_search import grid_search_qwen as grid_search
        elif args.model_family == "phi3":
            from aftermath_kv.decomposition.grid_search import grid_search_phi3 as grid_search
        grid_search(lm, args, dataloader, args.bases_dir, logger)
        logger.info("Grid search completed.")
    
    elapsed = time.time() - tick
    logger.info(f"=== Training finished in {elapsed:.2f}s ===")
    return


def _save_eigen_model(lm, args, logger):
    """Save the compressed model after eigen-attention decomposition."""
    from transformers import AutoConfig
    
    layers = lm.model.model.layers
    low_rank_config = []
    for i in range(len(layers)):
        low_rank_config.append([
            int(layers[i].self_attn.rank_kq), 
            int(layers[i].self_attn.rank_v)
        ])
    
    logger.info(f"Low-rank config: {low_rank_config}")
    
    config = AutoConfig.from_pretrained(
        args.model, 
        attn_implementation=args.attn_implementation, 
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    
    from aftermath_kv.runtime.loading import load_low_rank_model

    model2 = load_low_rank_model(
        args.model,
        config=config,
        rank_config=low_rank_config,
        device_map="cpu",
        torch_dtype=next(lm.model.parameters()).dtype,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )

    layers2 = model2.model.layers
    bias = getattr(config, 'attention_bias', False)
    
    for i in range(len(layers2)):
        if args.model_family == "phi3":
            source = layers[i].self_attn
            target = layers2[i].self_attn
            heads = config.num_key_value_heads
            width = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
            with torch.no_grad():
                encoder_k = source.K_encoder.to(source.k_proj.weight)
                decoder_k = source.K_decoder.to(source.k_proj.weight)
                encoder_v = source.V_encoder.to(source.v_proj.weight)
                decoder_v = source.V_decoder.to(source.v_proj.weight)
                target.q_proj.weight.copy_(source.q_proj.weight)
                target.k_proj_low.weight.copy_(torch.einsum(
                    "dr,hdn->hrn", encoder_k,
                    source.k_proj.weight.reshape(heads, width, -1)).reshape_as(target.k_proj_low.weight))
                target.k_proj_up.weight.copy_(decoder_k.T)
                target.v_proj_low.weight.copy_(torch.einsum(
                    "hdr,hdn->hrn", encoder_v,
                    source.v_proj.weight.reshape(heads, width, -1)).reshape_as(target.v_proj_low.weight))
                for query_head in range(config.num_attention_heads):
                    kv_head = query_head // (config.num_attention_heads // heads)
                    rank = target.value_rank
                    target.o_proj_up.weight[:, query_head * rank:(query_head + 1) * rank].copy_(
                        source.o_proj.weight[:, query_head * width:(query_head + 1) * width]
                        @ decoder_v[kv_head].T)
            continue
        # K projections
        layers2[i].self_attn.k_proj_low.weight.data = layers[i].self_attn.k_proj_low.weight.data
        if bias and layers[i].self_attn.k_proj_low.bias is not None:
            layers2[i].self_attn.k_proj_low.bias.data = layers[i].self_attn.k_proj_low.bias.data
        layers2[i].self_attn.k_proj_up.weight.data = layers[i].self_attn.k_proj_up.weight.data

        # V projections
        layers2[i].self_attn.v_proj_low.weight.data = layers[i].self_attn.v_proj_low.weight.data
        if bias and layers[i].self_attn.v_proj_low.bias is not None:
            layers2[i].self_attn.v_proj_low.bias.data = layers[i].self_attn.v_proj_low.bias.data

        # O projections
        layers2[i].self_attn.o_proj_up.weight.data = layers[i].self_attn.o_proj_up.weight.data
        if bias and layers[i].self_attn.o_proj_up.bias is not None:
            layers2[i].self_attn.o_proj_up.bias.data = layers[i].self_attn.o_proj_up.bias.data
    
    lm.model = model2

    if args.save_dir:
        if args.model_family == "phi3":
            from aftermath_kv.models.modeling_phi3_compressed import attention_states
            config.save_pretrained(args.save_dir)
            torch.save(attention_states(lm.model), Path(args.save_dir) / "phi3_attention_state.pt")
        else:
            lm.model.save_pretrained(args.save_dir)
        lm.tokenizer.save_pretrained(args.save_dir) 
        torch.save(low_rank_config, os.path.join(args.save_dir, 'low_rank_config.pt'))
        # Save model family info
        torch.save(args.model_family, os.path.join(args.save_dir, 'model_family.pt'))
        logger.info(f"EigenAttention model saved to {args.save_dir}")


if __name__ == "__main__":
    main()
