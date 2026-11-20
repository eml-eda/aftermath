"""Version-scoped vLLM adapter for a packed, asymmetric PALU latent cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.attention.attention import _encode_layer_name
from vllm.model_executor.layers.attention.attention import unified_attention_with_output
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backend import AttentionImpl
from vllm.v1.attention.backend import AttentionMetadataBuilder
from vllm.v1.kv_cache_interface import FullAttentionSpec


@dataclass
class PaluMetadata:
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    num_actual_tokens: int
    max_query_len: int


class PaluMetadataBuilder(AttentionMetadataBuilder[PaluMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        backend = vllm_config.model_config.hf_config.palu_engine.get("backend", "sdpa")
        return AttentionCGSupport.ALWAYS if backend == "triton" else AttentionCGSupport.NEVER

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        if common_prefix_len or common.causal is not True:
            raise ValueError("PALU supports causal attention without prefix reuse only")
        return PaluMetadata(
            common.query_start_loc,
            common.seq_lens,
            common.block_table_tensor,
            common.slot_mapping,
            common.num_actual_tokens,
            common.max_query_len,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        metadata = self.build(0, common_attn_metadata)
        # Capture should not walk a maximal context containing dummy page IDs.
        # These persistent seq_lens buffers are populated again before replay.
        metadata.seq_lens.fill_(1)
        return metadata


class PaluBackend(AttentionBackend):
    @staticmethod
    def get_name():
        # CUSTOM is a vLLM enum member; no override of the native backend registry.
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return PaluImpl

    @staticmethod
    def get_builder_cls():
        return PaluMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes():
        return [16]


class PaluImpl(AttentionImpl[PaluMetadata]):
    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads=None,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
        attn_type="decoder",
        kv_sharing_target_layer_name=None,
        *,
        owner,
    ):
        if (
            alibi_slopes is not None
            or sliding_window is not None
            or logits_soft_cap
            or kv_sharing_target_layer_name
            or attn_type != "decoder"
            or kv_cache_dtype not in {"auto", "float16", "bfloat16"}
        ):
            raise ValueError("Unsupported PALU attention configuration")
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads, self.kv_cache_dtype = num_kv_heads, kv_cache_dtype
        self.owner = owner

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise ValueError("Output quantization is not supported")
        if attn_metadata is None:
            output.zero_()
            return output
        owner = self.owner
        cache = (
            kv_cache.view(query.dtype) if kv_cache.dtype in {torch.int8, torch.uint8} else kv_cache
        )
        if cache.ndim != 4 or cache.shape[1] != 1 or cache.shape[-1] != owner.cache_width:
            raise RuntimeError(f"Unexpected PALU cache layout: {cache.shape}")
        if owner.backend_mode in {
            "triton",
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
            from palu_vllm.kernels import paged_attention
            from palu_vllm.kernels import write_cache
        else:
            from palu_vllm.reference import paged_attention
            from palu_vllm.reference import write_cache
        count = attn_metadata.num_actual_tokens
        write_cache(cache, key[:count], value[:count], attn_metadata.slot_mapping[:count])
        options = dict(
            kv_heads=owner.kv_heads,
            groups_v=owner.groups_v,
            rank_v=owner.rank_v,
            norm_weight=owner.k_norm.weight if owner.k_norm is not None else None,
            bias=owner.k_proj.bias,
            eps=owner.eps,
            rope_scaling=owner.rope_scaling,
        )
        if owner.backend_mode in {"triton_scores", "triton_palu_library"} and attn_metadata.max_query_len == 1:
            from palu_vllm.score_decode import paged_score_decode

            return paged_score_decode(
                owner, query, cache, attn_metadata, output,
                softmax_mode="library" if owner.backend_mode == "triton_palu_library" else "compatible",
            )
        if (
            owner.backend_mode
            in {
                "triton_decode",
                "triton_efficient",
                "triton_epilogue",
                "triton_cutlass",
                "triton_cutlass_zero8",
                "triton_compatible8",
            }
            and attn_metadata.max_query_len == 1
        ):
            from palu_vllm.kernels import paged_decode_gqa

            return paged_decode_gqa(
                query,
                cache,
                attn_metadata.block_table,
                attn_metadata.query_start_loc,
                attn_metadata.seq_lens,
                owner.k_proj.up,
                owner.inv_freq,
                splits=owner.decode_splits,
                reconstruction_panels=getattr(owner, "reconstruction_panels", None),
                arithmetic={
                    "triton_decode": "compensated",
                    "triton_efficient": "efficient_control",
                    "triton_epilogue": "efficient_epilogue",
                    "triton_cutlass": "efficient_cutlass",
                    "triton_cutlass_zero8": "efficient_cutlass_zero8",
                    "triton_compatible8": "efficient_cutlass_compatible",
                }[owner.backend_mode],
                output=output,
                **options,
            )
        if owner.backend_mode in {
            "sdpa",
            "triton_scores",
            "triton_palu_library",
            "triton_decode",
            "triton_materialized",
            "triton_efficient",
            "triton_epilogue",
            "triton_cutlass",
            "triton_cutlass_zero8",
            "triton_compatible8",
            "triton_compatible8_materialized",
        }:
            from palu_vllm.numerics import paged_sdpa

            return paged_sdpa(
                owner,
                query,
                cache,
                attn_metadata,
                output,
                decode_kernel=owner.backend_mode in {
                    "triton_materialized", "triton_compatible8_materialized"
                },
                decode_arithmetic=(
                    "efficient_cutlass_compatible"
                    if owner.backend_mode == "triton_compatible8_materialized"
                    else "compensated"
                ),
                decode_splits=(
                    owner.decode_splits
                    if owner.backend_mode == "triton_compatible8_materialized"
                    else 16
                ),
            )
        if owner.backend_mode == "triton":
            paged_attention(
                query,
                cache,
                attn_metadata.block_table,
                attn_metadata.query_start_loc,
                attn_metadata.seq_lens,
                owner.k_proj.up,
                owner.inv_freq,
                max_query_len=attn_metadata.max_query_len,
                output=output,
                **options,
            )
        else:
            output.copy_(
                paged_attention(
                    query,
                    cache,
                    attn_metadata.block_table,
                    attn_metadata.query_start_loc,
                    attn_metadata.seq_lens,
                    owner.k_proj.up,
                    owner.inv_freq,
                    **options,
                )
            )
        return output


class PaluAttentionLayer(Attention):
    def __init__(self, owner, cache_config, prefix):
        super().__init__(
            owner.heads,
            owner.dim,
            owner.dim**-0.5,
            num_kv_heads=owner.kv_heads,
            head_size_v=owner.rank_v,
            cache_config=cache_config,
            prefix=prefix,
            attn_backend=PaluBackend,
            owner=owner,
        )

    def get_kv_cache_spec(self, vllm_config):
        owner = self.impl.owner
        # One packed head slot, without query-head replication or max-rank padding.
        # FullAttentionSpec permits heterogeneous widths in UniformTypeKVCacheSpecs.
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=owner.groups_k * owner.rank_k,
            head_size_v=owner.groups_v * owner.rank_v,
            dtype=self.kv_cache_torch_dtype,
        )

    def forward(self, query, key, value):
        output = query.new_empty((query.shape[0], self.num_heads, self.head_size_v))
        if self.use_direct_call:
            unified_attention_with_output(query, key, value, output, self.layer_name)
        else:
            torch.ops.vllm.unified_attention_with_output(
                query, key, value, output, _encode_layer_name(self.layer_name)
            )
        return output.flatten(1)
