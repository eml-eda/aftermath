"""
Training functions for stief projection aftermath_kv.models.

Supports both Llama and Qwen3 architectures.
"""

import copy
import os
import time
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aftermath_kv.data.projections import (
    EarlyStopping,
    MultiHeadProjectionDataset,
    StiefProjectionDataset,
)
from aftermath_kv.decomposition.factors import (
    factor_diagnostics,
    make_factor,
    save_factor,
    stack_factors,
)
from aftermath_kv.decomposition.hooks import get_kqv
from aftermath_kv.environment import get_env
from aftermath_kv.training.losses import (
    append_jsonl,
    checkpoint_path,
    load_training_checkpoint,
    reconstruction_loss,
    save_training_checkpoint,
)


def get_decoder_layer_class(model_family):
    """Get the appropriate decoder layer class for the model family."""
    if model_family == "llama":
        from aftermath_kv.models.decompose_modules import LlamaStiefAttnDecoderLayer
        return LlamaStiefAttnDecoderLayer
    elif model_family == "qwen":
        from aftermath_kv.models.decompose_modules import Qwen3StiefAttnDecoderLayer
        return Qwen3StiefAttnDecoderLayer
    elif model_family == "phi3":
        from aftermath_kv.models.decompose_modules import Phi3StiefAttnDecoderLayer
        return Phi3StiefAttnDecoderLayer
    else:
        raise ValueError(f"Unknown model family: {model_family}")


# Cache for rotary embeddings to avoid recreating them
_rotary_emb_cache = {}


def _get_module_device(module):
    """Return the device that owns a module's parameters."""
    return next(module.parameters()).device


def _empty_cuda_cache():
    """Free cached CUDA memory when CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_position_embeddings_for_layer(layer, hidden_states, position_ids, model_family, config=None):
    """
    Compute position embeddings for standalone layer calls.
    Required for BOTH Llama and Qwen3 in transformers 5.x.
    
    In newer transformers, RoPE is computed at the model level, not per-layer.
    We need to create a rotary embedding module if the layer doesn't have one.
    """
    # Try to get rotary_emb from the layer's self_attn
    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'rotary_emb'):
        rotary_emb = layer.self_attn.rotary_emb
        cos, sin = rotary_emb(hidden_states, position_ids)
        return (cos, sin)
    
    # If not found, we need to create one using the config
    if config is not None:
        config_id = id(config)
        
        if config_id not in _rotary_emb_cache:
            if model_family == "qwen":
                from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
                _rotary_emb_cache[config_id] = Qwen3RotaryEmbedding(config=config)
            else:  # llama and other models
                from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
                _rotary_emb_cache[config_id] = LlamaRotaryEmbedding(config=config)
        
        rotary_emb = _rotary_emb_cache[config_id]
        rotary_emb = rotary_emb.to(hidden_states.device)
        cos, sin = rotary_emb(hidden_states, position_ids)
        return (cos, sin)
    
    raise RuntimeError(
        f"Cannot compute position embeddings for {model_family}: "
        "layer.self_attn.rotary_emb not found and no config provided."
    )


def _build_layer_kwargs(layer, inp, attention_mask, position_ids, layer_id, model_family, config=None):
    """Build kwargs dict for layer forward calls."""
    device = inp.device
    layer_attention_mask = attention_mask.to(device) if attention_mask is not None else None
    layer_position_ids = position_ids.to(device) if position_ids is not None else None
    kwargs = {
        "attention_mask": layer_attention_mask,
        "position_ids": layer_position_ids,
        "layer_idx": layer_id,
    }
    # In transformers 5.x, BOTH Llama and Qwen3 require position_embeddings
    position_embeddings = _get_position_embeddings_for_layer(
        layer, inp, layer_position_ids, model_family, config=config
    )
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    return kwargs


def _extract_hidden_states(output):
    """Extract hidden_states from layer output (handles both plain tensor and tuple returns)."""
    if isinstance(output, torch.Tensor):
        return output
    return output[0]


def _forward_with_attention(module, inputs, kwargs):
    captured = []
    def hook(_module, _inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        captured.append(value)
    handle = module.self_attn.register_forward_hook(hook)
    try:
        output = _extract_hidden_states(module(inputs, **kwargs))
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Attention module did not produce an output")
    return output, captured[0]


def _training_forward(layer, qlayer, inputs, attention_mask, position_ids, layer_id,
                      model_family, ori_model_config, loss_kind):
    qlayer_kwargs = _build_layer_kwargs(
        qlayer, inputs, attention_mask, position_ids, layer_id, model_family, ori_model_config
    )
    if loss_kind != "relative_attention_aux":
        return _extract_hidden_states(qlayer(inputs, **qlayer_kwargs)), None, None
    original_kwargs = _build_layer_kwargs(
        layer, inputs, attention_mask, position_ids, layer_id, model_family, ori_model_config
    )
    with torch.no_grad():
        _, reference_attention = _forward_with_attention(layer, inputs, original_kwargs)
    output, prediction_attention = _forward_with_attention(qlayer, inputs, qlayer_kwargs)
    return output, reference_attention, prediction_attention


def _relative_output_error(output_hr_batch, output_lr):
    """Compute the relative output error in fp32 to avoid fp16 overflow/inf losses."""
    output_hr_f32 = output_hr_batch.float()
    output_lr_f32 = output_lr.float()
    if output_hr_f32.shape != output_lr_f32.shape:
        raise ValueError(
            "Decoder reconstruction tensors must have identical shapes; "
            f"reference={tuple(output_hr_f32.shape)}, prediction={tuple(output_lr_f32.shape)}"
        )
    if output_hr_f32.ndim != 3:
        raise ValueError(
            f"Expected decoder outputs [batch, sequence, hidden], got {tuple(output_hr_f32.shape)}"
        )
    diff_norm = torch.linalg.vector_norm(output_hr_f32 - output_lr_f32, dim=(1, 2))
    ref_norm = torch.linalg.vector_norm(output_hr_f32, dim=(1, 2)).clamp_min(1e-8)
    return (diff_norm / ref_norm).mean()


def _tensor_outlier_stats(values, sample_limit=1_000_000):
    values = values.detach().float().abs().flatten()
    if values.numel() == 0:
        return {}
    population_size = values.numel()
    if population_size > sample_limit:
        stride = (population_size + sample_limit - 1) // sample_limit
        sample = values[::stride][:sample_limit]
    else:
        sample = values
    mean = sample.mean()
    std = sample.std(unbiased=False)
    centered = sample - mean
    kurtosis = centered.pow(4).mean() / std.clamp_min(1e-8).pow(4)
    median = sample.median().clamp_min(1e-8)
    return {
        "cache_abs_max": float(values.max()),
        "cache_abs_p99": float(torch.quantile(sample, 0.99)),
        "cache_abs_p999": float(torch.quantile(sample, 0.999)),
        "cache_abs_mean": float(mean),
        "cache_std": float(std),
        "cache_kurtosis": float(kurtosis),
        "cache_max_median_ratio": float(values.max() / median),
        "cache_stat_population_size": population_size,
        "cache_stat_sample_size": sample.numel(),
    }


@torch.no_grad()
def _final_decoder_metrics(DecoderLayer, layer, args, dataloader, factor_args, attention_mask,
                           position_ids, layer_id, ori_model_config, model_family):
    layer_device = _get_module_device(layer)
    layer_dtype = next(layer.parameters()).dtype
    batch = next(iter(dataloader))
    inputs = batch["fp_inp"].to(layer_device, dtype=layer_dtype)
    reference = batch["output_hr"].to(layer_device, dtype=layer_dtype)
    key_factor, rank_k, value_factor, rank_v = factor_args
    qlayer = DecoderLayer(
        layer, args, key_factor, rank_k, value_factor, rank_v, ori_model_config, layer_id
    ).to(layer_device).to(layer_dtype)
    captured = {}
    def capture(name):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            captured[name] = value.detach()
        return hook
    original_handle = layer.self_attn.register_forward_hook(capture("reference"))
    compressed_handle = qlayer.self_attn.register_forward_hook(capture("prediction"))
    try:
        original_kwargs = _build_layer_kwargs(
            layer, inputs, attention_mask, position_ids, layer_id, model_family, ori_model_config
        )
        _extract_hidden_states(layer(inputs, **original_kwargs))
        kwargs = _build_layer_kwargs(
            qlayer, inputs, attention_mask, position_ids, layer_id, model_family, ori_model_config
        )
        prediction = _extract_hidden_states(qlayer(inputs, **kwargs))
    finally:
        original_handle.remove()
        compressed_handle.remove()
    relative = _relative_output_error(reference, prediction)
    attention_relative = _relative_output_error(
        captured["reference"], captured["prediction"]
    )
    cosine = torch.nn.functional.cosine_similarity(
        reference.float().reshape(reference.shape[0], -1),
        prediction.float().reshape(prediction.shape[0], -1),
    ).mean()
    metrics = {
        "local_decoder_output_error": float(relative),
        "decoder_output_cosine": float(cosine),
        "reference_output_norm": float(torch.linalg.vector_norm(reference.float())),
        "prediction_output_norm": float(torch.linalg.vector_norm(prediction.float())),
        "attention_output_error": float(attention_relative),
    }
    return metrics


def train_model_keys(
    feat, 
    num_heads, 
    args, 
    target_rank, 
    layer, 
    fp_inps, 
    attention_mask, 
    position_ids, 
    layer_id, 
    ori_model_config, 
    model_family="llama",
    logger=None,
    num_epochs=50,
    batch_size=8,
    use_tensorboard=True,
    tensorboard_log_dir="runs",
    early_stopping_patience=None,
    early_stopping_min_delta=1e-6
):
    """Train a stief projection model for attention keys."""
    training_started = time.monotonic()
    DecoderLayer = get_decoder_layer_class(model_family)
    
    # Reshape features
    X = feat
    X = torch.transpose(X.reshape(X.shape[0], num_heads, -1), 0, 1)
    seq_len = X.shape[1] // args.nsamples
    X = torch.transpose(X.reshape(num_heads, args.nsamples, seq_len, -1), 0, 1)
    X = X.reshape(args.nsamples, -1, X.shape[-1])
    
    layer_device = _get_module_device(layer)
    if layer_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(layer_device)
    layer_dtype = next(layer.parameters()).dtype
    dtype = X.dtype
    X = X.to(torch.float32).cpu()
    
    head_dim = X.shape[-1]
    nsamples = args.nsamples

    if target_rank % num_heads:
        raise ValueError(f"Key rank {target_rank} must be divisible by {num_heads} KV heads")
    per_head_rank = target_rank // num_heads
    parameterization = getattr(args, "factor_parameterization", "mlp_qr")
    initialization = getattr(args, "factor_initialization", "random_orthogonal")
    from aftermath_kv.models.attention_layout import projection_views
    projection_weight = projection_views(layer.self_attn).k_weight.detach().view(num_heads, head_dim, -1)
    input_covariance = None
    if initialization == "covariance_weighted":
        hidden = fp_inps.detach().float().reshape(-1, fp_inps.shape[-1])
        input_covariance = hidden.transpose(0, 1) @ hidden / hidden.shape[0]
    model = make_factor(
        parameterization,
        head_dim,
        per_head_rank,
        initialization=initialization,
        samples=X.reshape(-1, head_dim),
        weight=projection_weight,
        input_covariance=input_covariance,
        regularization=getattr(args, "factor_regularization", "ridge"),
        regularization_weight=getattr(args, "factor_regularization_weight", 1e-3),
    ).to(layer_device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr_k, weight_decay=getattr(args, "weight_decay", 1e-4)
    )

    early_stopping = None
    if early_stopping_patience is not None:
        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            mode='min',
            verbose=True
        )

    writer = None
    if use_tensorboard and get_env("LOGGER", "none") == "tensorboard":
        from torch.utils.tensorboard import SummaryWriter

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_dir = os.path.join(
            tensorboard_log_dir, 
            f'layer_{layer_id}_keys_RANK_{target_rank}_{timestamp}'
        )
        writer = SummaryWriter(log_dir=log_dir)

    # Pre-compute high-res outputs
    with torch.no_grad():
        output_hr_list = []
        for j in range(nsamples):
            inp = fp_inps[j].unsqueeze(0).to(layer_device, dtype=layer_dtype)
            kwargs = _build_layer_kwargs(layer, inp, attention_mask, position_ids, layer_id, model_family, config=ori_model_config)
            output_hr_list.append(_extract_hidden_states(layer(inp, **kwargs)).detach().cpu())
        output_hr = torch.cat(output_hr_list, dim=0)

    dataset = StiefProjectionDataset(X, fp_inps, output_hr)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    total_steps = max(1, len(dataloader) * num_epochs)
    max_steps = int(getattr(args, "max_steps", 0))
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    model.train()
    best_loss = float('inf')
    best_state = copy.deepcopy(model.state_dict())
    global_step = 0
    start_epoch = 0
    checkpoint = checkpoint_path(
        getattr(args, "checkpoint_dir", None), layer_id, "keys", target_rank
    )
    resumed = load_training_checkpoint(
        checkpoint, models=[model], optimizer=optimizer, scheduler=scheduler
    )
    if resumed is not None:
        start_epoch, global_step, best_loss, states = resumed
        best_state = states[0]
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = args.lr_k
        scheduler.base_lrs = [args.lr_k for _ in scheduler.base_lrs]

    for epoch in range(start_epoch, num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs} - Keys")
        
        for batch_idx, batch in enumerate(pbar):
            X_batch = batch['X'].to(layer_device)
            fp_inp_batch = batch['fp_inp'].to(layer_device, dtype=layer_dtype)
            output_hr_batch = batch['output_hr'].to(layer_device, dtype=layer_dtype)

            factor = model.factor(X_batch.reshape(-1, X_batch.shape[-1]))
            
            qlayer = DecoderLayer(
                layer, args, factor, target_rank, None, None,
                ori_model_config, layer_id
            ).to(layer_device).to(layer_dtype)

            loss_kind = getattr(args, "reconstruction_loss", "relative")
            output_lr, reference_attention, prediction_attention = _training_forward(
                layer, qlayer, fp_inp_batch, attention_mask, position_ids, layer_id,
                model_family, ori_model_config, loss_kind,
            )
            batch_loss = reconstruction_loss(
                output_hr_batch,
                output_lr,
                loss_kind,
                reference_attention=reference_attention,
                prediction_attention=prediction_attention,
            )
            batch_loss = batch_loss + model.regularization_loss()
            
            del output_lr, reference_attention, prediction_attention, qlayer
            _empty_cuda_cache()

            if not torch.isfinite(batch_loss):
                logger.warning(
                    f"Skipping non-finite keys batch loss at layer {layer_id}, "
                    f"rank {target_rank}, epoch {epoch + 1}, batch {batch_idx}"
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad()
            batch_loss.backward()
            gradient_clip = float(getattr(args, "gradient_clip", 1.0))
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=gradient_clip if gradient_clip > 0 else float("inf")
            )
            optimizer.step()
            model.retract_()
            scheduler.step()
            
            epoch_loss += batch_loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': f'{batch_loss.item():.6f}'})
            
            if writer is not None:
                writer.add_scalar('Loss/train_step', batch_loss.item(), global_step)
            
            global_step += 1
            append_jsonl(
                getattr(args, "metrics_path", None),
                {
                    "event": "train_step",
                    "layer": layer_id,
                    "pathway": "keys",
                    "rank": target_rank,
                    "parameterization": parameterization,
                    "step": global_step,
                    "loss": float(batch_loss.detach()),
                    "gradient_norm": float(gradient_norm),
                },
            )
            if max_steps > 0 and global_step >= max_steps:
                break

        if num_batches == 0:
            raise RuntimeError(
                f"No finite keys batches remained at layer {layer_id}, rank {target_rank}, epoch {epoch + 1}"
            )
        avg_epoch_loss = epoch_loss / num_batches
        logger.info(f"Epoch {epoch + 1} | Keys | Avg Loss: {avg_epoch_loss:.6f}")
        
        if writer is not None:
            writer.add_scalar('Loss/epoch', avg_epoch_loss, epoch)

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_state = copy.deepcopy(model.state_dict())

        save_training_checkpoint(
            checkpoint,
            models=[model],
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_loss=best_loss,
            best_states=[best_state],
        )
        if max_steps > 0 and global_step >= max_steps:
            break

        if early_stopping is not None and early_stopping(avg_epoch_loss):
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        factor = model.factor(X.reshape(-1, X.shape[-1]).to(layer_device))
        factor = factor.detach().to(dtype)
        compressed = X.to(layer_device).float() @ factor.encoder.float()
    final_metrics = _final_decoder_metrics(
        DecoderLayer, layer, args, dataloader, (factor, target_rank, None, None),
        attention_mask, position_ids, layer_id, ori_model_config, model_family,
    )
    training_seconds = time.monotonic() - training_started
    peak_memory = torch.cuda.max_memory_allocated(layer_device) if layer_device.type == "cuda" else 0

    logger.info(f"Keys training completed. Best loss: {best_loss:.6f}")
    metrics = {"event": "training_complete", "layer": layer_id, "pathway": "keys"}
    metrics.update(
        {
            "rank": target_rank,
            "achieved_cache_ratio": target_rank / (num_heads * head_dim),
            "parameterization": parameterization,
            "initialization": initialization,
            "regularization": getattr(args, "factor_regularization", "ridge"),
            "seed": args.seed,
            "calibration_size": args.nsamples,
            "sequence_length": args.seqlen,
            "optimizer": "AdamW",
            "learning_rate": args.lr_k,
            "weight_decay": getattr(args, "weight_decay", 1e-4),
            "training_steps": global_step,
            "training_wall_clock": training_seconds,
            "peak_gpu_memory": peak_memory,
            "best_loss": best_loss,
            "trainable_parameters": sum(value.numel() for value in model.parameters()),
            "dtype": str(layer_dtype),
            "loss": getattr(args, "reconstruction_loss", "relative"),
            "gradient_norm": float(gradient_norm) if "gradient_norm" in locals() else None,
            "head_group_size": num_heads,
        }
    )
    metrics.update(factor_diagnostics(factor))
    metrics.update(final_metrics)
    metrics.update(_tensor_outlier_stats(compressed))
    append_jsonl(getattr(args, "metrics_path", None), metrics)
    
    if writer is not None:
        writer.close()
    
    return factor


def train_all_values_jointly(
    feat, 
    num_heads, 
    args, 
    target_rank, 
    layer, 
    fp_inps, 
    attention_mask, 
    position_ids, 
    layer_id, 
    ori_model_config, 
    model_family="llama",
    logger=None,
    num_epochs=50,
    batch_size=8,
    use_tensorboard=True,
    tensorboard_log_dir="runs",
    early_stopping_patience=None,
    early_stopping_min_delta=1e-6
):
    """Train stief projection models for all attention heads jointly."""
    training_started = time.monotonic()
    DecoderLayer = get_decoder_layer_class(model_family)
    
    X = feat
    X = torch.transpose(X.reshape(X.shape[0], num_heads, -1), 0, 1)
    
    layer_device = _get_module_device(layer)
    if layer_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(layer_device)
    layer_dtype = next(layer.parameters()).dtype
    dtype = X.dtype
    X = X.to(torch.float32).cpu()

    head_dim = X.shape[-1]
    nsamples = args.nsamples
    
    if target_rank % num_heads:
        raise ValueError(f"Value rank {target_rank} must be divisible by {num_heads} KV heads")
    per_head_rank = target_rank // num_heads
    parameterization = getattr(args, "factor_parameterization", "mlp_qr")
    initialization = getattr(args, "factor_initialization", "random_orthogonal")
    from aftermath_kv.models.attention_layout import projection_views
    projection_weight = projection_views(layer.self_attn).v_weight.detach().view(num_heads, head_dim, -1)
    input_covariance = None
    if initialization == "covariance_weighted":
        hidden = fp_inps.detach().float().reshape(-1, fp_inps.shape[-1])
        input_covariance = hidden.transpose(0, 1) @ hidden / hidden.shape[0]
    group_size = int(getattr(args, "value_head_group_size", 1))
    if group_size <= 0 or num_heads % group_size:
        raise ValueError(
            f"value_head_group_size={group_size} must divide num_key_value_heads={num_heads}"
        )
    head_groups = tuple(
        tuple(range(start, start + group_size))
        for start in range(0, num_heads, group_size)
    )
    models = [
        make_factor(
            parameterization,
            head_dim,
            per_head_rank,
            initialization=initialization,
            samples=torch.cat([X[head] for head in group], dim=0),
            weight=projection_weight[list(group)],
            input_covariance=input_covariance,
            regularization=getattr(args, "factor_regularization", "ridge"),
            regularization_weight=getattr(args, "factor_regularization_weight", 1e-3),
        ).to(layer_device)
        for group in head_groups
    ]
    
    all_params = []
    for model in models:
        all_params.extend(list(model.parameters()))
    
    optimizer = torch.optim.AdamW(
        all_params, lr=args.lr_v, weight_decay=getattr(args, "weight_decay", 1e-4)
    )

    early_stopping = None
    if early_stopping_patience is not None:
        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            mode='min',
            verbose=True
        )
    
    writer = None
    if use_tensorboard and get_env("LOGGER", "none") == "tensorboard":
        from torch.utils.tensorboard import SummaryWriter

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_dir = os.path.join(
            tensorboard_log_dir, 
            f'layer_{layer_id}_values_RANK_{target_rank}_{timestamp}'
        )
        writer = SummaryWriter(log_dir=log_dir)

    # Pre-compute high-res outputs
    with torch.no_grad():
        output_hr_list = []
        for j in range(nsamples):
            inp = fp_inps[j].unsqueeze(0).to(layer_device, dtype=layer_dtype)
            kwargs = _build_layer_kwargs(layer, inp, attention_mask, position_ids, layer_id, model_family, config=ori_model_config)
            output_hr_list.append(_extract_hidden_states(layer(inp, **kwargs)).detach().cpu())
        output_hr = torch.cat(output_hr_list, dim=0)

    seq_len = X.shape[1] // nsamples
    X = X.reshape(num_heads, nsamples, seq_len, -1)
    
    dataset = MultiHeadProjectionDataset(X, fp_inps, output_hr)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    total_steps = max(1, len(dataloader) * num_epochs)
    max_steps = int(getattr(args, "max_steps", 0))
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    
    for model in models:
        model.train()
    
    best_loss = float('inf')
    best_states = [copy.deepcopy(model.state_dict()) for model in models]
    global_step = 0
    start_epoch = 0
    checkpoint = checkpoint_path(
        getattr(args, "checkpoint_dir", None), layer_id, "values", target_rank
    )
    resumed = load_training_checkpoint(
        checkpoint, models=models, optimizer=optimizer, scheduler=scheduler
    )
    if resumed is not None:
        start_epoch, global_step, best_loss, best_states = resumed
    
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = args.lr_v
        scheduler.base_lrs = [args.lr_v for _ in scheduler.base_lrs]
    for epoch in range(start_epoch, num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs} - Values")
        
        for batch_idx, batch in enumerate(pbar):
            X_batch = batch['X'].to(layer_device)
            fp_inp_batch = batch['fp_inp'].to(layer_device, dtype=layer_dtype)
            output_hr_batch = batch['output_hr'].to(layer_device, dtype=layer_dtype)

            group_factors = [
                model.factor(X_batch[:, group].reshape(-1, X_batch.shape[-1]))
                for group, model in zip(head_groups, models, strict=True)
            ]
            factors = [group_factors[head // group_size] for head in range(num_heads)]
            value_factor = stack_factors(factors)

            qlayer = DecoderLayer(
                layer, args, None, None, value_factor, target_rank,
                ori_model_config, layer_id
            ).to(layer_device).to(layer_dtype)

            loss_kind = getattr(args, "reconstruction_loss", "relative")
            output_lr, reference_attention, prediction_attention = _training_forward(
                layer, qlayer, fp_inp_batch, attention_mask, position_ids, layer_id,
                model_family, ori_model_config, loss_kind,
            )
            batch_loss = reconstruction_loss(
                output_hr_batch,
                output_lr,
                loss_kind,
                reference_attention=reference_attention,
                prediction_attention=prediction_attention,
            )
            batch_loss = batch_loss + sum(model.regularization_loss() for model in models)
            
            del output_lr, reference_attention, prediction_attention, qlayer
            _empty_cuda_cache()

            if not torch.isfinite(batch_loss):
                logger.warning(
                    f"Skipping non-finite values batch loss at layer {layer_id}, "
                    f"rank {target_rank}, epoch {epoch + 1}, batch {batch_idx}"
                )
                optimizer.zero_grad(set_to_none=True)
                continue
            
            optimizer.zero_grad()
            batch_loss.backward()
            gradient_clip = float(getattr(args, "gradient_clip", 1.0))
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                all_params, max_norm=gradient_clip if gradient_clip > 0 else float("inf")
            )
            optimizer.step()
            for model in models:
                model.retract_()
            scheduler.step()
            
            epoch_loss += batch_loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': f'{batch_loss.item():.6f}'})
            
            if writer is not None:
                writer.add_scalar('Loss/train_step', batch_loss.item(), global_step)
            
            global_step += 1
            append_jsonl(
                getattr(args, "metrics_path", None),
                {
                    "event": "train_step",
                    "layer": layer_id,
                    "pathway": "values",
                    "rank": target_rank,
                    "parameterization": parameterization,
                    "step": global_step,
                    "loss": float(batch_loss.detach()),
                    "gradient_norm": float(gradient_norm),
                },
            )
            if max_steps > 0 and global_step >= max_steps:
                break
        
        if num_batches == 0:
            raise RuntimeError(
                f"No finite values batches remained at layer {layer_id}, rank {target_rank}, epoch {epoch + 1}"
            )
        avg_epoch_loss = epoch_loss / num_batches
        logger.info(f"Epoch {epoch + 1} | Values | Avg Loss: {avg_epoch_loss:.6f}")
        
        if writer is not None:
            writer.add_scalar('Loss/epoch', avg_epoch_loss, epoch)
        
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_states = [copy.deepcopy(model.state_dict()) for model in models]

        save_training_checkpoint(
            checkpoint,
            models=models,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_loss=best_loss,
            best_states=best_states,
        )
        if max_steps > 0 and global_step >= max_steps:
            break
        
        if early_stopping is not None and early_stopping(avg_epoch_loss):
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break
    
    for model, state in zip(models, best_states, strict=True):
        model.load_state_dict(state)
        model.eval()
    
    with torch.no_grad():
        seq_len = X.shape[2]
        X = X.reshape(num_heads, nsamples * seq_len, -1).to(layer_device)
        group_factors = [
            model.factor(torch.cat([X[head] for head in group], dim=0))
            for group, model in zip(head_groups, models, strict=True)
        ]
        factors = [group_factors[head // group_size] for head in range(num_heads)]
        value_factor = stack_factors(factors).detach().to(dtype)
        compressed = torch.einsum("hnd,hdr->hnr", X.float(), value_factor.encoder.float())
    final_metrics = _final_decoder_metrics(
        DecoderLayer, layer, args, dataloader, (None, None, value_factor, target_rank),
        attention_mask, position_ids, layer_id, ori_model_config, model_family,
    )
    training_seconds = time.monotonic() - training_started
    peak_memory = torch.cuda.max_memory_allocated(layer_device) if layer_device.type == "cuda" else 0

    logger.info(f"Values training completed. Best loss: {best_loss:.6f}")
    metrics = {"event": "training_complete", "layer": layer_id, "pathway": "values"}
    metrics.update(
        {
            "rank": target_rank,
            "achieved_cache_ratio": target_rank / (num_heads * head_dim),
            "parameterization": parameterization,
            "initialization": initialization,
            "regularization": getattr(args, "factor_regularization", "ridge"),
            "seed": args.seed,
            "calibration_size": args.nsamples,
            "sequence_length": args.seqlen,
            "optimizer": "AdamW",
            "learning_rate": args.lr_v,
            "weight_decay": getattr(args, "weight_decay", 1e-4),
            "training_steps": global_step,
            "training_wall_clock": training_seconds,
            "peak_gpu_memory": peak_memory,
            "best_loss": best_loss,
            "trainable_parameters": sum(
                value.numel() for model in models for value in model.parameters()
            ),
            "dtype": str(layer_dtype),
            "loss": getattr(args, "reconstruction_loss", "relative"),
            "gradient_norm": float(gradient_norm) if "gradient_norm" in locals() else None,
            "head_group_size": group_size,
            "num_head_groups": len(head_groups),
        }
    )
    metrics.update(factor_diagnostics(value_factor))
    metrics.update(final_metrics)
    metrics.update(_tensor_outlier_stats(compressed))
    append_jsonl(getattr(args, "metrics_path", None), metrics)
    
    if writer is not None:
        writer.close()

    return value_factor


def train_stief_layer(
    layer, 
    fp_inps, 
    args, 
    num_heads, 
    layer_id, 
    attention_mask, 
    position_ids, 
    ori_model_config, 
    model_family="llama",
    logger=None
):
    """
    Train stief projections for a single decoder layer.
    
    Supports both Llama and Qwen3 architectures.
    """
    feat_k, feat_q, feat_v = get_kqv(layer, fp_inps, args, attention_mask, position_ids, model_family, config=ori_model_config)
    del feat_q
    
    num_epochs = args.num_epochs
    batch_size_k = args.batch_size_k
    batch_size_v = args.batch_size_v
    rank_k_list = args.rank_k_list
    rank_v_list = args.rank_v_list
    
    # Get bases_dir from args, with fallback to default
    bases_dir = getattr(args, 'bases_dir', 'decomposed_bases')
    
    layer_bases = {}

    full_rank = num_heads * feat_k.shape[-1]
    for rk, rv in zip(rank_k_list, rank_v_list, strict=False):
        logger.info(f"Layer {layer_id}: Training with target rank K={rk}, V={rv}")
        if rk == full_rank and rv == full_rank:
            logger.info(
                f"Layer {layer_id}: rank {full_rank} is the exact identity; "
                "skipping unnecessary factor training"
            )
            continue
        
        basis_v = train_all_values_jointly(
            feat_v.view(-1, feat_v.shape[-1]), 
            num_heads, args, target_rank=rv, 
            layer=layer, fp_inps=fp_inps, 
            attention_mask=attention_mask, position_ids=position_ids, 
            layer_id=layer_id, ori_model_config=ori_model_config, 
            model_family=model_family,
            logger=logger, num_epochs=num_epochs, batch_size=batch_size_v,
            early_stopping_patience=args.early_stopping_patience_v,
            early_stopping_min_delta=1e-6,
        )
        
        basis_kq = train_model_keys(
            feat_k.view(-1, feat_k.shape[-1]), 
            num_heads, args, target_rank=rk, 
            layer=layer, fp_inps=fp_inps, 
            attention_mask=attention_mask, position_ids=position_ids, 
            layer_id=layer_id, ori_model_config=ori_model_config, 
            model_family=model_family,
            logger=logger, num_epochs=num_epochs, batch_size=batch_size_k,
            early_stopping_patience=args.early_stopping_patience_k,
            early_stopping_min_delta=1e-6,
        )
        
        save_dir = f"{bases_dir}/layer_{layer_id}"
        os.makedirs(save_dir, exist_ok=True)
        
        rank_dir_keys = f"{save_dir}/KEYS/RANK_{rk}"
        os.makedirs(rank_dir_keys, exist_ok=True)
        rank_dir_values = f"{save_dir}/VALUES/RANK_{rv}"
        os.makedirs(rank_dir_values, exist_ok=True)
        
        basis_kq_cpu = basis_kq.detach().cpu()
        basis_v_cpu = basis_v.detach().cpu()
        save_factor(f"{rank_dir_keys}/basis_kq.pt", basis_kq_cpu)
        save_factor(f"{rank_dir_values}/basis_v.pt", basis_v_cpu)
        layer_bases[(rk, rv)] = (basis_kq_cpu, basis_v_cpu)
        
        logger.info(f"Layer {layer_id}: Saved bases for rank K={rk}, V={rv}")
    
    return layer_bases


# Backward compatibility alias
def train_stief_llama_layer(*args, **kwargs):
    """Legacy function - calls train_stief_layer with model_family='llama'."""
    kwargs['model_family'] = 'llama'
    return train_stief_layer(*args, **kwargs)
