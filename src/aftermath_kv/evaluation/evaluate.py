import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from lm_eval import evaluator
from lm_eval.utils import make_table

from aftermath_kv.artifacts import load_method_config, load_rank_config, sha256_file
from aftermath_kv.campaign_controls import PAUSED_EVALUATION_EXIT_CODE, math_pause_for_output
from aftermath_kv.data.evaluation import get_eval_loaders
from aftermath_kv.evaluation.numerics import ensure_finite_tensor, evaluation_dtype


def parse_device_ids(device_str: str) -> list[int]:
    """Parse a comma-separated CUDA device list into integer ids."""
    device_ids = []
    for part in str(device_str).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            device_ids.append(int(part))
        except ValueError as exc:
            raise ValueError(f"Invalid device id '{part}' in --devices") from exc
    return device_ids


def build_max_memory(device_ids: list[int]) -> dict[int, str]:
    """Build a conservative per-device VRAM budget for sharded HF loading."""
    max_memory = {}
    for dev_id in device_ids:
        props = torch.cuda.get_device_properties(dev_id)
        total_gib = max(1, int(props.total_memory * 0.9 / (1024 ** 3)))
        max_memory[dev_id] = f"{total_gib}GiB"
    return max_memory


def normalize_device_ref(device_ref):
    """Normalize a Hugging Face device_map entry into a torch.device."""
    if device_ref in (None, "cpu", "disk"):
        return None
    if isinstance(device_ref, int):
        return torch.device(f"cuda:{device_ref}")
    if isinstance(device_ref, str):
        return torch.device(device_ref)
    if isinstance(device_ref, torch.device):
        return device_ref
    raise TypeError(f"Unsupported device map entry: {device_ref!r}")


def get_input_device(model, fallback_device: str) -> torch.device:
    """Return the device that should receive model inputs."""
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        for module_name in ("model.embed_tokens", "transformer.embed_tokens"):
            normalized = normalize_device_ref(hf_device_map.get(module_name))
            if normalized is not None:
                return normalized

        for device_name in hf_device_map.values():
            normalized = normalize_device_ref(device_name)
            if normalized is not None:
                return normalized

    return torch.device(fallback_device)


def configure_eval_devices(args):
    """Resolve device loading strategy for evaluation."""
    if getattr(args, "cpu_offload", False) and args.multigpu:
        raise ValueError("--cpu_offload is a single-GPU mode; do not combine it with --multigpu")
    if not torch.cuda.is_available():
        return "cpu", None, torch.device("cpu"), []

    if getattr(args, "cpu_offload", False):
        device_id = int(args.device)
        gpu_gib = int(args.gpu_memory_gib)
        cpu_gib = int(args.cpu_memory_gib)
        if gpu_gib <= 0 or cpu_gib <= 0:
            raise ValueError("CPU-offload memory budgets must be positive")
        total_gib = int(torch.cuda.get_device_properties(device_id).total_memory / 1024**3)
        if gpu_gib >= total_gib:
            raise ValueError("--gpu_memory_gib must leave GPU headroom for execution")
        return "auto", {device_id: f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"}, torch.device(f"cuda:{device_id}"), [device_id]

    if args.multigpu:
        device_ids = parse_device_ids(args.devices) if args.devices else list(range(torch.cuda.device_count()))
        if len(device_ids) < 2:
            raise ValueError("--multigpu evaluation requires at least two CUDA devices")
        return "balanced", build_max_memory(device_ids), torch.device(f"cuda:{device_ids[0]}"), device_ids

    device = torch.device(f"cuda:{args.device}")
    return str(device), None, device, [int(args.device)]


def get_model_family(model_path: str) -> str:
    """
    Determine model family from model path or saved model info.

    Checks:
    1. model_info.json (saved by build_compressed_model.py)
    2. config.json model_type field
    3. Model path name heuristics
    """
    model_info_path = os.path.join(model_path, 'model_info.json')
    if os.path.exists(model_info_path):
        with open(model_info_path) as f:
            info = json.load(f)
        return info.get('model_family', 'llama')

    config_path = os.path.join(model_path, 'config.json')
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
        model_type = config.get('model_type', '').lower()
        if 'qwen' in model_type:
            return 'qwen'
        if 'llama' in model_type:
            return 'llama'
        if model_type == 'phi3':
            return 'phi3'

    path_lower = model_path.lower()
    if 'qwen' in path_lower:
        return 'qwen'
    if 'llama' in path_lower:
        return 'llama'
    if 'phi' in path_lower:
        return 'phi3'

    return 'llama'


def _handle_non_serializable(o):
    if isinstance(o, np.int64) or isinstance(o, np.int32):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def bounded_generation_tokens(prompt_tokens: int, total_tokens: int, requested: int) -> int:
    """Reserve two tokens for tokenizer/model bookkeeping within a total context cap."""
    remaining = total_tokens - prompt_tokens - 2
    if remaining < 1:
        raise ValueError(
            f"Math prompt uses {prompt_tokens} tokens and does not fit the "
            f"{total_tokens}-token context with room for an answer"
        )
    return min(requested, remaining)


def _result_payload_for_task(all_results, task_name):
    payload = {}
    if "evaluation" in all_results:
        payload["evaluation"] = all_results["evaluation"]
    if "compression" in all_results:
        payload["compression"] = all_results["compression"]
    if task_name in all_results.get("ppl", {}):
        payload["ppl"] = {task_name: all_results["ppl"][task_name]}
    lm_eval_results = all_results.get("lm_eval", {})
    if task_name in lm_eval_results:
        if task_name == "longbench":
            payload["lm_eval"] = {
                name: result
                for name, result in lm_eval_results.items()
                if name == "longbench" or name.startswith("longbench_")
            }
        else:
            payload["lm_eval"] = {task_name: lm_eval_results[task_name]}
    return payload


def compute_kv_compression_ratio(model_path: str, model_type: str, config=None) -> dict:
    """
    Compute KV cache compression ratio from saved config files.
    
    For compressed models (eigen/learned_qr), compares the per-layer ranks
    to the original full-rank dimensions.
    
    Args:
        model_path: Path to the model directory
        model_type: One of "baseline", "eigen", "learned_qr"
        config: Optional HuggingFace config (loaded if not provided)
        
    Returns:
        dict with compression metrics:
            - compression_ratio: Overall KV cache compression ratio
            - original_kv_size: Original KV cache size per token (elements)
            - compressed_kv_size: Compressed KV cache size per token (elements)
            - per_layer_ranks: List of (rank_k, rank_v) per layer
            - num_layers: Number of layers
            - original_kv_dim: Original KV dimension per layer
    """
    from transformers import AutoConfig
    
    if config is None:
        config = AutoConfig.from_pretrained(model_path)
    
    # Get model dimensions
    num_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    original_kv_dim = num_kv_heads * head_dim  # Per layer, for K or V
    
    # Original KV cache size (per token, per layer): K + V
    original_kv_per_layer = 2 * original_kv_dim
    original_kv_total = num_layers * original_kv_per_layer
    
    if model_type == "baseline":
        return {
            "compression_ratio": 1.0,
            "original_kv_size": original_kv_total,
            "compressed_kv_size": original_kv_total,
            "per_layer_ranks": [[original_kv_dim, original_kv_dim]] * num_layers,
            "num_layers": num_layers,
            "original_kv_dim": original_kv_dim,
            "model_type": "baseline",
        }
    
    if model_type not in {"eigen", "learned_qr", "palu", "recalkv", "matryoshka_kv"}:
        raise ValueError(f"Unknown model_type: {model_type}")

    if model_type in {"palu", "recalkv", "matryoshka_kv"}:
        palu_config = load_method_config(model_path, model_type)
        if palu_config is None:
            raise FileNotFoundError(f"No Palu configuration found in {model_path}")
        compressed_kv_total = sum(
            sum(layer["k"]) + sum(layer["v"]) for layer in palu_config["layers"]
        )
        return {
            "compression_ratio": compressed_kv_total / original_kv_total,
            "original_kv_size": original_kv_total,
            "compressed_kv_size": compressed_kv_total,
            "per_layer_ranks": [
                [sum(layer["k"]), sum(layer["v"])] for layer in palu_config["layers"]
            ],
            "num_layers": num_layers,
            "original_kv_dim": original_kv_dim,
            "model_type": model_type,
        }

    rank_config = load_rank_config(model_path)
    if rank_config is None:
        raise FileNotFoundError(f"No rank configuration found in {model_path}")

    compressed_kv_total = sum(rank_k + rank_v for rank_k, rank_v in rank_config)
    return {
        "compression_ratio": compressed_kv_total / original_kv_total,
        "original_kv_size": original_kv_total,
        "compressed_kv_size": compressed_kv_total,
        "per_layer_ranks": rank_config,
        "num_layers": num_layers,
        "original_kv_dim": original_kv_dim,
        "model_type": model_type,
    }


def print_compression_stats(compression_info: dict):
    """Pretty print compression statistics."""
    print("\n" + "=" * 60)
    print("KV CACHE COMPRESSION STATISTICS")
    print("=" * 60)
    
    print(f"Model type: {compression_info['model_type']}")
    print(f"Number of layers: {compression_info['num_layers']}")
    print(f"Original KV dim per layer: {compression_info['original_kv_dim']}")
    print(f"Original KV size (total): {compression_info['original_kv_size']} elements/token")
    print(f"Compressed KV size (total): {compression_info['compressed_kv_size']} elements/token")
    print(f"\n>>> Compression Ratio: {compression_info['compression_ratio']:.4f} ({compression_info['compression_ratio']*100:.2f}%)")
    print(f">>> Memory Savings: {(1 - compression_info['compression_ratio'])*100:.2f}%")
    
    if compression_info['model_type'] != "baseline":
        ranks = compression_info['per_layer_ranks']
        rank_k_values = [r[0] for r in ranks]
        rank_v_values = [r[1] for r in ranks]
        
        print("\nPer-layer rank statistics:")
        print(f"  Rank K - min: {min(rank_k_values)}, max: {max(rank_k_values)}, avg: {np.mean(rank_k_values):.1f}")
        print(f"  Rank V - min: {min(rank_v_values)}, max: {max(rank_v_values)}, avg: {np.mean(rank_v_values):.1f}")
        
        print("\nPer-layer ranks [rank_k, rank_v]:")
        for i, (rk, rv) in enumerate(ranks[:3]):
            orig = compression_info['original_kv_dim']
            layer_ratio = (rk + rv) / (2 * orig)
            print(f"  Layer {i:2d}: [{rk:4d}, {rv:4d}] -> {layer_ratio:.2%} of original")
        if len(ranks) > 6:
            print("  ...")
        for i, (rk, rv) in enumerate(ranks[-3:], start=len(ranks)-3):
            orig = compression_info['original_kv_dim']
            layer_ratio = (rk + rv) / (2 * orig)
            print(f"  Layer {i:2d}: [{rk:4d}, {rv:4d}] -> {layer_ratio:.2%} of original")
    
    print("=" * 60 + "\n")


@torch.no_grad()
def evaluate_ppl(model, tokenizer, datasets_str, device, seqlen=2048, fixed_inputs_path=None):
    """
    Evaluate perplexity on wikitext2/c4 using the same method as evaluate_sinq.py:
    - Tokenize entire test set into one long tensor
    - Split into non-overlapping chunks of seqlen
    - Compute NLL via model backbone + lm_head
    - Return exp(avg_nll)
    """
    from tqdm import tqdm

    results = {}
    use_cache = model.config.use_cache
    model.config.use_cache = False
    model.eval()
    fixed_inputs = torch.load(fixed_inputs_path, map_location="cpu", weights_only=True) if fixed_inputs_path else None

    for dataset_name in datasets_str.split(","):
        dataset_name = dataset_name.strip()
        if not dataset_name:
            continue

        print(f"\nEvaluating PPL on: {dataset_name}")
        if fixed_inputs is None:
            testloader = get_eval_loaders(dataset_name, tokenizer, seqlen=seqlen)
        else:
            from types import SimpleNamespace

            tokens = fixed_inputs[dataset_name]
            if tokens.dtype != torch.long or tokens.ndim != 2 or tokens.shape[0] != 1 or tokens.shape[1] % seqlen:
                raise ValueError("Fixed PPL inputs must be contiguous int64 [1, N * seqlen] tokens")
            testloader = SimpleNamespace(input_ids=tokens)
        
        # Handle different return formats from get_eval_loaders
        if isinstance(testloader, list):
            # Random samples format (list of (inp, tar) tuples)
            nlls = []
            for inp, tar in tqdm(testloader, desc=f"PPL [{dataset_name}]"):
                batch = inp.to(device)
                outputs = model.model(batch)
                hidden_states = outputs[0]
                logits = model.lm_head(hidden_states)
                ensure_finite_tensor(logits, f"{dataset_name} PPL logits")
                shift_logits = logits[:, :-1, :]
                shift_labels = tar[:, 1:].to(device)
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                ensure_finite_tensor(loss, f"{dataset_name} PPL loss")
                neg_log_likelihood = loss.float() * seqlen
                nlls.append(neg_log_likelihood)
            
            ppl = torch.exp(torch.stack(nlls).sum() / (len(testloader) * seqlen))
        else:
            # Continuous tensor format
            testenc = testloader.input_ids
            nsamples = testenc.numel() // seqlen
            
            nlls = []
            for i in tqdm(range(nsamples), desc=f"PPL [{dataset_name}]"):
                batch = testenc[:, (i * seqlen) : ((i + 1) * seqlen)].to(device)
                outputs = model.model(batch)
                hidden_states = outputs[0]
                logits = model.lm_head(hidden_states)
                ensure_finite_tensor(logits, f"{dataset_name} PPL logits")
                shift_logits = logits[:, :-1, :]
                shift_labels = testenc[:, (i * seqlen) : ((i + 1) * seqlen)][:, 1:].to(device)
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                ensure_finite_tensor(loss, f"{dataset_name} PPL loss")
                neg_log_likelihood = loss.float() * seqlen
                nlls.append(neg_log_likelihood)
            
            ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen))
        ensure_finite_tensor(ppl, f"{dataset_name} perplexity")
        print(f"{dataset_name} PPL: {ppl.item():.4f}")
        results[dataset_name] = ppl.item()

    model.config.use_cache = use_cache
    return results


def reset_eval_memory_stats(device_ids):
    """Initialize CUDA before accessing its allocator in a cold evaluator."""
    if not device_ids:
        return
    torch.cuda.init()
    for device_id in device_ids:
        torch.cuda.get_device_properties(device_id)
        torch.cuda.reset_peak_memory_stats(device_id)


def load_model(args):
    """
    Load model based on model_type (baseline, eigen, learned_qr).
    Supports both Llama and Qwen3 model families.
    """
    from transformers import AutoConfig, AutoTokenizer
    
    device_map, max_memory, fallback_device, device_ids = configure_eval_devices(args)
    print(f"Target device map: {device_map}")
    if max_memory is not None:
        print(f"Evaluation placement budgets: {max_memory}")
    reset_eval_memory_stats(device_ids)
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, cache_dir=args.cache_dir, revision=args.revision)
    config = AutoConfig.from_pretrained(
        args.model_path, 
        attn_implementation="sdpa",
        cache_dir=args.cache_dir,
        revision=args.revision,
    )

    model_family = get_model_family(args.model_path)
    print(f"Detected model family: {model_family}")
    model_dtype = evaluation_dtype(config, getattr(args, "dtype", None))
    print(f"Evaluation dtype: {model_dtype}")
    
    if args.model_type == "baseline":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            config=config,
            torch_dtype=model_dtype,
            device_map=device_map,
            max_memory=max_memory,
            cache_dir=args.cache_dir,
            revision=args.revision,
        )
        
    elif args.model_type in {"eigen", "learned_qr"}:
        from aftermath_kv.runtime.loading import load_low_rank_model

        rank_config = load_rank_config(args.model_path)
        if rank_config is None:
            raise FileNotFoundError(f"No rank configuration found in {args.model_path}")
        print(f"Loaded {args.model_type} rank config: {rank_config}")
        model = load_low_rank_model(
            args.model_path,
            config=config,
            rank_config=rank_config,
            torch_dtype=model_dtype,
            device_map=device_map,
            max_memory=max_memory,
            cache_dir=args.cache_dir,
        )
    elif args.model_type in {"palu", "recalkv"}:
        from aftermath_kv.runtime.loading import load_palu_model

        palu_config = load_method_config(args.model_path, args.model_type)
        if palu_config is None:
            raise FileNotFoundError(f"No {args.model_type} configuration found in {args.model_path}")
        model = load_palu_model(
            args.model_path,
            config=config,
            palu_config=palu_config,
            torch_dtype=model_dtype,
            device_map=device_map,
            max_memory=max_memory,
            cache_dir=args.cache_dir,
        )
    elif args.model_type == "matryoshka_kv":
        from aftermath_kv.runtime.matryoshka_loading import load_matryoshka_model

        if load_method_config(args.model_path, args.model_type) is None:
            raise FileNotFoundError(
                f"No {args.model_type} configuration found in {args.model_path}"
            )
        model = load_matryoshka_model(
            args.model_path,
            config=config,
            torch_dtype=model_dtype,
            device_map=device_map,
            max_memory=max_memory,
            cache_dir=args.cache_dir,
        )
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")
    
    model.eval()
    model.config.use_cache = True
    if hasattr(model, "generation_config"):
        model.generation_config.use_cache = True
    input_device = get_input_device(model, str(fallback_device))
    print(f"Model input device: {input_device}")
    if getattr(model, "hf_device_map", None) is not None:
        print(f"Resolved HF device map: {model.hf_device_map}")
    print("Enabled KV cache for evaluation.")
    print("Model loaded successfully!")
    return model, tokenizer, config, input_device


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate AfterMath and matched-budget KV-cache compression baselines",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    # Model arguments
    parser.add_argument("--model_path", "-m", type=str, required=True,
                        help="Path to model (HF model name or local path)")
    parser.add_argument("--revision", type=str, default=None, help="Pinned Hugging Face revision")
    parser.add_argument("--model_type", type=str, default="baseline",
                        choices=["baseline", "eigen", "learned_qr", "palu", "recalkv", "matryoshka_kv"],
                        help="Checkpoint adapter; use palu for PALU/AfterMath, learned_qr for MLP+QR/DirectQR")
    parser.add_argument("--cache_dir", type=str, default="./HF_cache",
                        help="Cache directory for models and datasets")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default=None,
                        help="Explicit evaluation precision; use bfloat16 for Qwen3-32B. "
                             "Omitting this preserves legacy FP16 defaults (BF16 for Phi).")
    
    # Task arguments
    parser.add_argument("--tasks", "-t", type=str, default="",
                        help="Comma-separated list of lm-eval tasks (e.g., 'arc_easy,hellaswag')")
    parser.add_argument("--num_fewshot", "-f", type=int, default=0,
                        help="Number of few-shot examples")
    
    # Evaluation arguments
    parser.add_argument("--batch_size", "-b", type=int, default=1,
                        help="Batch size for evaluation")
    parser.add_argument("--limit", "-L", type=float, default=None,
                        help="Limit number of examples per task")
    parser.add_argument("--device", type=str, default="0",
                        help="Device to use")
    parser.add_argument("--multigpu", action="store_true",
                        help="Shard the model across multiple GPUs for evaluation")
    parser.add_argument("--devices", type=str, default="",
                        help="Comma-separated GPU ids for multi-GPU evaluation (e.g. '0,1,2,3')")
    parser.add_argument("--cpu_offload", action="store_true",
                        help="Use one GPU with CPU weight offload, preserving checkpoint tensors")
    parser.add_argument("--gpu_memory_gib", type=int, default=80,
                        help="GPU weight-placement budget for --cpu_offload; leave activation headroom")
    parser.add_argument("--cpu_memory_gib", type=int, default=64,
                        help="CPU weight-placement budget for --cpu_offload")
    parser.add_argument("--max_length", type=int, default=2048,
                        help="Maximum sequence length to use during evaluation and rolling loglikelihood")
    parser.add_argument("--seed", type=int, default=None,
                        help="Set all lm-eval random seeds for a reproducible run")
    parser.add_argument("--ppl_inputs", type=str, default=None,
                        help="Materialized fixed WikiText/C4 token tensors for paired PPL studies")
    parser.add_argument("--math_total_tokens", type=int, default=None,
                        help="Cap each math prompt plus generation to this many tokens")
    parser.add_argument("--math_max_new_tokens", type=int, default=None,
                        help="Optional lower math generation cap for a smoke test")
    parser.add_argument(
        "--longbench_protocol",
        choices=("lm_eval", "palu"),
        default="lm_eval",
        help="Use PALU-style middle truncation, chat prompting, and prediction logging for LongBench",
    )
    
    # Output arguments
    parser.add_argument("--output_path", "-o", type=str, default=None,
                        help="Path to save results")
    parser.add_argument("--verbosity", "-v", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity")
    
    # Compression stats only (no evaluation)
    parser.add_argument("--compression_stats_only", action="store_true",
                        help="Only compute and print compression stats, don't run evaluation")
    
    return parser


def main():
    parser = setup_parser()
    args = parser.parse_args()
    pause = math_pause_for_output(args.output_path, (args.tasks or "").split(","))
    if pause is not None:
        print(f"Math evaluation paused by {pause}; no model will be loaded.", flush=True)
        raise SystemExit(PAUSED_EVALUATION_EXIT_CODE)
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Compute compression statistics (can be done without loading the full model)
    print("\nComputing KV cache compression statistics...")
    try:
        compression_info = compute_kv_compression_ratio(
            args.model_path, 
            args.model_type
        )
        print_compression_stats(compression_info)
    except FileNotFoundError as e:
        print(f"Warning: Could not compute compression stats: {e}")
        compression_info = None
    
    # If only compression stats requested, exit here
    if args.compression_stats_only:
        print("Compression stats only mode - skipping evaluation.")
        return
    
    # Need at least one task. wikitext2/c4 are routed to manual PPL evaluation.
    if not args.tasks:
        print("Error: Must specify at least one task with --tasks")
        return
    
    # Load model
    print(f"Loading {args.model_type} model from {args.model_path}...")
    model, tokenizer, config, input_device = load_model(args)
    
    all_results = {"evaluation": {
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        "requested_dtype": args.dtype,
        "limit": args.limit,
        "max_length": args.max_length,
        "seed": args.seed,
        "ppl_inputs": args.ppl_inputs,
        "ppl_inputs_sha256": (
            sha256_file(Path(args.ppl_inputs))
            if args.ppl_inputs else None
        ),
        "num_fewshot": args.num_fewshot,
        "cpu_offload": args.cpu_offload,
        "device_map": getattr(model, "hf_device_map", None),
        "finite_checks": {"likelihood_logits": True, "likelihood_scores": True, "ppl": True},
    }}

    requested_tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    ppl_task_names = {"wikitext2", "c4"}
    ppl_tasks = [task for task in requested_tasks if task in ppl_task_names]
    lm_eval_tasks = [task for task in requested_tasks if task not in ppl_task_names]
    
    # ---- PPL evaluation (manual, matching evaluate_sinq.py) ----
    if ppl_tasks:
        print("\n" + "=" * 60)
        print("PERPLEXITY EVALUATION (manual)")
        print("=" * 60)
        ppl_results = evaluate_ppl(model, tokenizer, ",".join(ppl_tasks), str(input_device),
                                   seqlen=args.max_length, fixed_inputs_path=args.ppl_inputs)
        all_results["ppl"] = ppl_results
        print("\nPPL Results:")
        for ds_name, ppl_val in ppl_results.items():
            print(f"  {ds_name}: {ppl_val:.4f}")
    
    # ---- LongBench direct generation, matching PALU's evaluation protocol ----
    palu_longbench_tasks = (
        [task for task in lm_eval_tasks if task.startswith("longbench_")]
        if args.longbench_protocol == "palu"
        else []
    )
    if palu_longbench_tasks:
        from aftermath_kv.evaluation.longbench import evaluate_longbench_palu

        longbench_results = evaluate_longbench_palu(
            model,
            tokenizer,
            task_names=palu_longbench_tasks,
            model_family=get_model_family(args.model_path),
            input_device=input_device,
            max_length=args.max_length,
            output_path=Path(args.output_path) if args.output_path else None,
            limit=args.limit,
        )
        all_results.setdefault("lm_eval", {}).update(longbench_results)
        all_results["evaluation"].update({
            "longbench_protocol": "palu",
            "truncation": "middle",
            "max_input_tokens": args.max_length,
            "chat_template": "model_and_task_specific",
            "qwen_thinking": False,
            "predictions_saved": bool(args.output_path),
        })
        print("\nPALU-PROTOCOL LONGBENCH RESULTS")
        for task_name, task_results in longbench_results.items():
            metrics = {
                name: value
                for name, value in task_results.items()
                if "stderr" not in name
            }
            print(f"  {task_name}: {metrics}")

    # ---- Other zero-shot task evaluation (via lm-eval harness) ----
    standard_lm_eval_tasks = [
        task for task in lm_eval_tasks if task not in palu_longbench_tasks
    ]
    if standard_lm_eval_tasks:
        from aftermath_kv.evaluation.numerics import FiniteCheckingHFLM

        if args.math_total_tokens is not None:
            if args.math_total_tokens <= 2 or args.math_total_tokens != args.max_length:
                raise ValueError("--math_total_tokens must equal --max_length and exceed 2")
            if args.math_max_new_tokens is not None and args.math_max_new_tokens < 1:
                raise ValueError("--math_max_new_tokens must be positive")
            if any(task not in {"aime25", "hendrycks_math500"} for task in standard_lm_eval_tasks):
                raise ValueError("--math_total_tokens is only supported for aime25 and hendrycks_math500")

            class ContextBoundedHFLM(FiniteCheckingHFLM):
                def generate_until(self, requests, disable_tqdm=False):
                    adjusted = []
                    caps = []
                    for request in requests:
                        context, kwargs = request.args
                        prompt_tokens = len(self.tok_encode(context))
                        requested = int(kwargs.get("max_gen_toks", self.max_gen_toks))
                        if args.math_max_new_tokens is not None:
                            requested = min(requested, args.math_max_new_tokens)
                        cap = bounded_generation_tokens(
                            prompt_tokens, args.math_total_tokens, requested
                        )
                        adjusted.append(replace(
                            request,
                            arguments=(context, {**kwargs, "max_gen_toks": cap}),
                        ))
                        caps.append(cap)
                    outputs = super().generate_until(adjusted, disable_tqdm=disable_tqdm)
                    self.math_generation_caps.extend(caps)
                    self.math_cap_hits += sum(
                        len(self.tok_encode(output, add_special_tokens=False)) >= cap
                        for output, cap in zip(outputs, caps, strict=True)
                    )
                    return outputs

            lm_class = ContextBoundedHFLM
        else:
            lm_class = FiniteCheckingHFLM

        lm = lm_class(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            device=str(input_device),
            max_length=args.max_length,
        )
        if args.math_total_tokens is not None:
            lm.math_generation_caps = []
            lm.math_cap_hits = 0
        
        from lm_eval.tasks import TaskManager
        task_manager = TaskManager(args.verbosity)
        task_names = task_manager.match_tasks(standard_lm_eval_tasks)
        
        if not task_names:
            print(f"No matching tasks found for: {standard_lm_eval_tasks}")
            print(f"Available tasks: {task_manager.all_tasks[:20]}...")
        else:
            print(f"\nRunning evaluation on tasks: {task_names}")
            
            results = evaluator.simple_evaluate(
                model=lm,
                tasks=task_names,
                num_fewshot=args.num_fewshot,
                batch_size=args.batch_size,
                device=str(input_device),
                limit=args.limit,
                verbosity=args.verbosity,
                **({
                    "random_seed": args.seed,
                    "numpy_random_seed": args.seed,
                    "torch_random_seed": args.seed,
                    "fewshot_random_seed": args.seed,
                } if args.seed is not None else {}),
            )
            
            if results is not None:
                all_results["evaluation"]["checked_likelihood_forward_calls"] = lm.checked_forward_calls
                all_results.setdefault("lm_eval", {}).update(results.get("results", {}))
                if args.math_total_tokens is not None:
                    all_results["evaluation"].update({
                        "math_total_tokens": args.math_total_tokens,
                        "math_max_new_tokens": args.math_max_new_tokens,
                        "math_generation_requests": len(lm.math_generation_caps),
                        "math_generation_cap_hits": lm.math_cap_hits,
                        "num_fewshot": args.num_fewshot,
                        "seed": args.seed,
                    })
                
                print("\n" + "=" * 60)
                print("LM-EVAL RESULTS")
                print("=" * 60)
                print(make_table(results))
    
    # ---- Summary ----
    print("\n" + "=" * 60)
    print("FULL RESULTS SUMMARY")
    print("=" * 60)
    
    if "ppl" in all_results:
        print("\nPerplexity:")
        for ds_name, ppl_val in all_results["ppl"].items():
            print(f"  {ds_name}: {ppl_val:.4f}")
    
    if "lm_eval" in all_results:
        print("\nZero-shot tasks:")
        for task_name, task_results in all_results["lm_eval"].items():
            # Print the main accuracy metric
            acc = task_results.get("acc,none", task_results.get("acc_norm,none", "N/A"))
            print(f"  {task_name}: {acc}")
    
    if input_device.type == "cuda":
        all_results["evaluation"]["peak_gpu_memory_gib"] = (
            torch.cuda.max_memory_allocated(input_device) / 1024**3
        )
    if compression_info is not None:
        # Add compression info
        all_results["compression"] = {
            "ratio": compression_info["compression_ratio"],
            "memory_savings_percent": (1 - compression_info["compression_ratio"]) * 100,
            "original_kv_size": compression_info["original_kv_size"],
            "compressed_kv_size": compression_info["compressed_kv_size"],
            "model_type": compression_info["model_type"],
        }
        print(f"\nKV Cache Compression: {compression_info['compression_ratio']:.2%} of original")
        print(f"Memory Savings: {(1 - compression_info['compression_ratio'])*100:.2f}%")
    
    print("=" * 60)
    
    # Save results
    if args.output_path:
        Path(args.output_path).mkdir(parents=True, exist_ok=True)

        saved_files = []
        for task_name in ppl_tasks + lm_eval_tasks:
            payload = _result_payload_for_task(all_results, task_name)
            if not payload:
                continue

            output_file = Path(args.output_path) / f"results_{task_name}.json"
            with open(output_file, "w") as f:
                json.dump(payload, f, indent=2, default=_handle_non_serializable)
            saved_files.append(output_file)

        if saved_files:
            for output_file in saved_files:
                print(f"Results saved to {output_file}")
        else:
            print(f"No task results were saved to {args.output_path}")


if __name__ == "__main__":
    main()
