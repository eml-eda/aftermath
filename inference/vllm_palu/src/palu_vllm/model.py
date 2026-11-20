"""Native vLLM decoder/MLP/sampling with checkpoint-exact PALU attention."""

from __future__ import annotations

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer
from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.model_executor.models.llama import LlamaMLP
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.models.utils import extract_layer_index

from palu_vllm.backend import PaluAttentionLayer
from palu_vllm.bundle import layer_geometry
from palu_vllm.numerics import HFRMSNorm
from palu_vllm.numerics import decode_split_count
from palu_vllm.numerics import numerical_mode
from palu_vllm.numerics import separate_mlp
from palu_vllm.reference import rotate


class HFCompatibleMLP(LlamaMLP):
    def forward(self, hidden_states):
        return separate_mlp(self, hidden_states)


class KProjection(nn.Module):
    def __init__(self, hidden, groups, group_dim, rank, bias):
        super().__init__()
        self.down = nn.Linear(hidden, groups * rank, bias=False)
        self.up = nn.Parameter(torch.empty(groups, group_dim, rank))
        self.bias = nn.Parameter(torch.empty(groups, group_dim)) if bias else None


class VProjection(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.down = nn.Linear(hidden, width, bias=False)


class PaluAttention(nn.Module):
    def __init__(self, config, cache_config, prefix):
        super().__init__()
        index = extract_layer_index(prefix)
        engine = config.palu_engine
        layer = engine["layers"][index]
        geo = layer_geometry(config.to_dict(), layer)
        self.heads, self.kv_heads, self.dim = geo["heads"], geo["kv_heads"], geo["dim"]
        self.groups_k, self.groups_v = geo["groups_k"], geo["groups_v"]
        self.rank_k, self.rank_v = geo["rank_k"], geo["rank_v"]
        self.cache_width = geo["width_k"] + geo["width_v"]
        self.backend_mode = engine.get("backend", "sdpa")
        self.decode_splits = decode_split_count(engine)
        if self.backend_mode not in {
            "triton",
            "reference",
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
        }:
            raise ValueError(f"Unknown backend mode: {self.backend_mode}")
        if self.backend_mode in {"triton_scores", "triton_palu_library"} and (self.dim != 128 or self.decode_splits != 1):
            raise ValueError("Score staging requires head_dim=128 and decode_splits=1")
        self.eps = config.rms_norm_eps
        self.rope_scaling = float(engine["attention_scaling"])
        self.register_buffer(
            "inv_freq", torch.tensor(engine["inv_freq"], dtype=torch.float32), persistent=False
        )
        bias = bool(getattr(config, "attention_bias", False))
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.dim, bias=bias)
        self.k_proj = KProjection(
            config.hidden_size,
            self.groups_k,
            self.kv_heads // self.groups_k * self.dim,
            self.rank_k,
            bool(layer.get("projection_bias", bias)),
        )
        self.v_proj = VProjection(config.hidden_size, geo["width_v"])
        self.o_proj = nn.Linear(self.heads * self.rank_v, config.hidden_size, bias=bias)
        if config.model_type == "qwen3":
            norm_class = HFRMSNorm if numerical_mode(engine) == "hf" else RMSNorm
            self.q_norm = norm_class(self.dim, eps=self.eps)
            self.k_norm = norm_class(self.dim, eps=self.eps)
        else:
            self.q_norm = self.k_norm = None
        self.attn = PaluAttentionLayer(self, cache_config, prefix + ".attn")

    def forward(self, positions, hidden_states):
        query = self.q_proj(hidden_states).view(-1, self.heads, self.dim)
        if self.q_norm is not None:
            query = self.q_norm(query)
        query = rotate(query, positions.unsqueeze(-1), self.inv_freq, self.rope_scaling)
        keys = self.k_proj.down(hidden_states).view(-1, self.groups_k, self.rank_k)
        values = self.v_proj.down(hidden_states).view(-1, self.groups_v, self.rank_v)
        return self.o_proj(self.attn(query, keys, values))

    def _apply(self, fn, recurse=True):
        frequency = self.inv_freq
        result = super()._apply(fn, recurse)
        self.inv_freq = frequency.to(device=self.inv_freq.device, dtype=torch.float32)
        return result


class PaluDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config, prefix="", config=None):
        nn.Module.__init__(self)
        config = config or vllm_config.model_config.hf_config
        self.self_attn = PaluAttention(config, vllm_config.cache_config, prefix + ".self_attn")
        hf = numerical_mode(config.palu_engine) == "hf"
        if hf and config.hidden_act != "silu":
            raise ValueError("HF-compatible PALU currently requires SiLU")
        mlp_class = HFCompatibleMLP if hf else LlamaMLP
        norm_class = HFRMSNorm if hf else RMSNorm
        self.mlp = mlp_class(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            bias=bool(getattr(config, "mlp_bias", False)),
            prefix=prefix + ".mlp",
        )
        self.input_layernorm = norm_class(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = norm_class(config.hidden_size, eps=config.rms_norm_eps)


class PaluForCausalLM(LlamaForCausalLM):
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    def __init__(self, *, vllm_config, prefix=""):
        parallel = vllm_config.parallel_config
        cache = vllm_config.cache_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("The first PALU engine release supports one GPU per instance")
        if (
            vllm_config.quant_config is not None
            or vllm_config.speculative_config is not None
            or cache.enable_prefix_caching
            or cache.sliding_window is not None
            or cache.block_size != 16
            or cache.cache_dtype != "auto"
        ):
            raise ValueError(
                "PALU requires block_size=16, auto cache dtype, no quantization, "
                "prefix reuse, sliding window, or speculative decoding"
            )
        engine = vllm_config.model_config.hf_config.palu_engine
        if numerical_mode(engine) not in {"native", "hf"}:
            raise ValueError("PALU numerics must be native or hf")
        dtype_name = str(vllm_config.model_config.dtype).removeprefix("torch.")
        if dtype_name != engine["storage_dtype"]:
            raise ValueError("Engine dtype must match the checkpoint storage dtype")
        if engine.get("backend") in {"triton_scores", "triton_palu_library"} and dtype_name != "float16":
            raise ValueError("Experimental score staging is FP16 only")
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=PaluDecoderLayer)
        if engine.get("backend") in {"triton_compatible8", "triton_scores", "triton_palu_library"} and dtype_name == "float16":
            from palu_vllm.reconstruction_dispatch import discover

            tables = {}
            capacity = ((vllm_config.model_config.max_model_len + 15) // 16) * 16
            for layer in self.model.layers:
                attention = layer.self_attn
                # Complete MMA16 groups do not shift at any supported tile width.
                if attention.rank_k % 16 != 8:
                    continue
                shape = tuple(attention.k_proj.up.shape)
                # Discovery is qualified for this Qwen3-8B bundle geometry.
                # Other geometries retain the existing explicit 32-wide path;
                # they require independent qualification, not guessed dispatch.
                if shape[:2] != (2, 512):
                    continue
                if shape not in tables:
                    tables[shape] = discover(*shape, capacity, attention.k_proj.up.device)
                table, metadata = tables[shape]
                attention.register_buffer("reconstruction_panels", table, persistent=False)
                attention.reconstruction_dispatch = metadata
        if numerical_mode(engine) == "hf":
            self.model.norm = HFRMSNorm(
                vllm_config.model_config.hf_config.hidden_size,
                eps=vllm_config.model_config.hf_config.rms_norm_eps,
            )
        # AutoWeightsLoader delegates to LlamaModel.load_weights, whose default
        # mapper fuses Q/K/V. PALU retains separate attention projections; only
        # the native MLP gate/up weights should be stacked.
        self.model.hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_stacked={
                ".gate_proj": (".gate_up_proj", 0),
                ".up_proj": (".gate_up_proj", 1),
            }
        )

    def load_weights(self, weights):
        # V-up is retained in the immutable export for provenance, but is inactive:
        # refinement has directly optimized o_proj and it must not be re-folded.
        weights = (
            (name, value)
            for name, value in weights
            if not name.endswith((".v_proj.up", ".v_proj.bias"))
        )
        return AutoWeightsLoader(self).load_weights(weights)


def runtime_storage(model) -> dict:
    """Worker-side physical accounting, including alignment and allocator padding."""
    from vllm.model_executor.layers.attention.attention import Attention

    layers = []
    cache_storages = {}
    reconstruction_dispatch = {}
    dispatch_storages = {}
    for module in model.modules():
        if hasattr(module, "reconstruction_dispatch"):
            metadata = module.reconstruction_dispatch
            key = f"{metadata['groups']}x{metadata['width']}x{metadata['rank']}"
            reconstruction_dispatch[key] = metadata
            table_storage = module.reconstruction_panels.untyped_storage()
            dispatch_storages[table_storage.data_ptr()] = table_storage.nbytes()
        if isinstance(module, Attention):
            cache = module.kv_cache
            if cache.numel():
                typed = (
                    cache.view(module.kv_cache_torch_dtype)
                    if cache.dtype in {torch.int8, torch.uint8}
                    else cache
                )
                storage = typed.untyped_storage()
                cache_storages[storage.data_ptr()] = (storage.nbytes(), typed.shape[0])
                layers.append(
                    {
                        "shape": list(typed.shape),
                        "strides": list(typed.stride()),
                        "block_stride_bytes": typed.stride(0) * typed.element_size(),
                        "logical_bytes_per_block": typed[0].numel() * typed.element_size(),
                        "allocated_view_bytes": typed.numel() * typed.element_size(),
                        "storage_bytes": typed.untyped_storage().nbytes(),
                    }
                )
    storages = {
        p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in model.parameters()
    }
    return {
        "layers": layers,
        "weight_bytes": sum(storages.values()),
        "cache_pool_bytes": sum(size for size, blocks in cache_storages.values()),
        "physical_bytes_per_token": sum(size / blocks for size, blocks in cache_storages.values())
        / 16,
        "logical_bytes_per_token": sum(layer["logical_bytes_per_block"] for layer in layers) / 16,
        "reconstruction_dispatch": reconstruction_dispatch,
        "reconstruction_dispatch_bytes": sum(dispatch_storages.values()),
    }
