import math
import warnings

import torch
import torch.nn.functional as F
from torch import nn
from transformers.cache_utils import Cache
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
from transformers.models.qwen3.modeling_qwen3 import (
    apply_rotary_pos_emb as qwen3_apply_rotary_pos_emb,
)
from transformers.models.qwen3.modeling_qwen3 import repeat_kv as qwen3_repeat_kv
from transformers.utils import logging

from aftermath_kv.decomposition.factors import as_factor_pair
from aftermath_kv.models.attention import attention_forward

logger = logging.get_logger(__name__)


def _encode_attention_heads(states, encoder):
    """Apply a shared or per-head encoder to [batch, heads, seq, dim]."""
    if encoder.ndim == 2:
        return torch.matmul(states, encoder)
    return torch.einsum("bnsd,ndr->bnsr", states, encoder)


def _decode_attention_heads(states, decoder):
    """Apply a shared or per-head decoder to [batch, heads, seq, rank]."""
    if decoder.ndim == 2:
        return torch.matmul(states, decoder)
    return torch.einsum("bnsr,nrd->bnsd", states, decoder)


def _get_llama_rope_theta(config):
    """
    Get rope_theta from LlamaConfig, compatible with transformers 4.x and 5.x.
    
    In transformers 5.x, rope_theta may not be a direct attribute.
    """
    # Try direct attribute first (transformers 4.x)
    if hasattr(config, 'rope_theta') and config.rope_theta is not None:
        return config.rope_theta
    
    # Try rope_scaling dict (some versions store it there)
    if hasattr(config, 'rope_scaling') and config.rope_scaling is not None:
        if isinstance(config.rope_scaling, dict):
            if 'rope_theta' in config.rope_scaling:
                return config.rope_scaling['rope_theta']
            if 'base' in config.rope_scaling:
                return config.rope_scaling['base']
    
    # Default value for Llama models
    return 10000.0


def _init_rope_llama(module, config, head_dim, max_position_embeddings, rope_theta):
    """Initialize RoPE embeddings compatible with transformers 4.57+"""
    # In newer transformers, LlamaRotaryEmbedding handles all scaling internally via config
    module.rotary_emb = LlamaRotaryEmbedding(config=config)


class LlamaEigenAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, basis_kq, rank_kq, basis_v, rank_v, ori_layer, config: LlamaConfig, layer_idx: int | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
                "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = _get_llama_rope_theta(config)
        self.is_causal = True

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        # assert self.num_key_value_heads == self.num_heads #Does not support Grouped Query Attn now.
        
        self.rank_kq = rank_kq
        self.rank_v = rank_v

        org_weight_k = ori_layer.k_proj.weight
        org_bias_k = ori_layer.k_proj.bias
        bias = config.attention_bias
        projection_factory = {"device": org_weight_k.device, "dtype": org_weight_k.dtype}
        basis_kq = basis_kq.to(**projection_factory)
        basis_v = basis_v.to(**projection_factory)

        self.k_proj_low = torch.nn.Linear(self.hidden_size, self.rank_kq, bias=config.attention_bias, **projection_factory)
        self.k_proj_up = torch.nn.Linear(self.rank_kq // self.num_key_value_heads, self.head_dim, bias=False, **projection_factory)
        
        self.q_proj = ori_layer.q_proj

        k = self.rank_kq//self.num_key_value_heads
        u = basis_kq
        # u = torch.matmul(hadamard, u)
        u = u[:, 0:k]
        for i in range(self.num_key_value_heads):
            # per attention head decomposition for K and Q
            self.k_proj_low.weight.data[i*k:(i+1)*k, :] = torch.matmul(u.t(), org_weight_k[i*self.head_dim:(i+1)*self.head_dim, :])
            if bias:
                self.k_proj_low.bias.data[i*k:(i+1)*k] = torch.matmul(u.t(), org_bias_k[i*self.head_dim:(i+1)*self.head_dim]) 

        self.k_proj_up.weight.data = u.contiguous()
        
        # decompose V
        org_weight_v = ori_layer.v_proj.weight
        org_bias_v = ori_layer.v_proj.bias

        k = self.rank_v//self.num_key_value_heads
        self.v_proj_low = torch.nn.Linear(self.hidden_size, self.rank_v, bias=bias, **projection_factory)
        
        for i in range(self.num_key_value_heads):
            u = basis_v[i]
            # u = torch.matmul(hadamard, u)
            u = u[:, 0:k]
            self.v_proj_low.weight.data[i*k:(i+1)*k, :] = torch.matmul(u.t(), org_weight_v[i*self.head_dim:(i+1)*self.head_dim, :])
            if bias:
                self.v_proj_low.bias.data[i*k:(i+1)*k] = torch.matmul(u.t(), org_bias_v[i*self.head_dim:(i+1)*self.head_dim])

        bias = ori_layer.o_proj.bias is not None
        self.o_proj_up = torch.nn.Linear(k * self.num_heads, self.hidden_size, bias=bias, **projection_factory)
        org_weight_out = ori_layer.o_proj.weight
        org_bias_out = ori_layer.o_proj.bias

        k = self.rank_v//self.num_key_value_heads
        for i in range(self.num_key_value_heads):
            u = basis_v[i]
            # u = torch.matmul(hadamard, u)
            u = u[:, 0:k]
            for j in range(self.num_key_value_groups):
                idx = i*self.num_key_value_groups + j
                self.o_proj_up.weight.data[:, idx*k:(idx+1)*k] = torch.matmul(org_weight_out[:, self.head_dim*idx : (idx+1)*self.head_dim], u)
        self.o_proj_up.bias = org_bias_out


        _init_rope_llama(self, config, self.head_dim, self.max_position_embeddings, self.rope_theta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states_low = self.k_proj_low(hidden_states)
            value_states_low = self.v_proj_low(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states_low = key_states_low.view(bsz, q_len, self.num_key_value_heads, self.rank_kq // self.num_key_value_heads).transpose(1, 2)
        value_states_low = value_states_low.view(bsz, q_len, self.num_key_value_heads, self.rank_v // self.num_key_value_heads).transpose(1, 2)

        # Get cos, sin BEFORE cache update
        cos, sin = self.rotary_emb(value_states_low, position_ids)
        
        #note : we same KV cache before applying rope embedding in  its low dimensional form. The low dim KV are projected back and Rope is applied online
        past_key_value = getattr(self, "past_key_value", past_key_value)
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states_low, value_states_low = past_key_value.update(key_states_low, value_states_low, self.layer_idx, cache_kwargs)

        key_states = self.k_proj_up(key_states_low)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states_low = repeat_kv(value_states_low, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask
        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states_low)

        # attn_output = self.v_proj_up(attn_output)
        if attn_output.size() != (bsz, self.num_heads, q_len, self.rank_v //self.num_key_value_heads):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.rank_v // self.num_key_value_heads)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(bsz, q_len,self.num_heads * (self.rank_v // self.num_key_value_heads))

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            attn_output = self.o_proj_up(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
    

class LlamaEigenAttnDecoderLayer(nn.Module):
    def __init__(self, 
                 ori_layer,
                 args,
                 basis_kq,
                 rank_kq,
                 basis_v,
                 rank_v,
                 config: LlamaConfig, 
                 layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        # self.self_attn = LLAMA_ATTENTION_CLASSES[config._attn_implementation](config=config, layer_idx=layer_idx)
        self.self_attn = LlamaEigenAttention(basis_kq, rank_kq, basis_v, rank_v, ori_layer.self_attn, config=config, layer_idx=layer_idx)


        # self.mlp = LlamaMLP(config)
        self.mlp = ori_layer.mlp
        # self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = ori_layer.input_layernorm
        # self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = ori_layer.post_attention_layernorm

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.FloatTensor, tuple[torch.FloatTensor, torch.FloatTensor] | None]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*):
                attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,
                query_sequence_length, key_sequence_length)` if default attention is used.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            , stacklevel=2)

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs
  

class LlamaStiefAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, basis_kq, rank_kq, basis_v, rank_v, ori_layer, config: LlamaConfig, layer_idx: int | None = None, logger=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
                "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = _get_llama_rope_theta(config)
        self.is_causal = True
        #self.logger = logger

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        # assert self.num_key_value_heads == self.num_heads #Does not support Grouped Query Attn now.
        
        if basis_kq is not None:
            self.using_kq_decomposition = True
            self.rank_kq = rank_kq
            k = self.rank_kq//self.num_key_value_heads
            key_factor = as_factor_pair(basis_kq, k)
            # Keep externally owned optimizer parameters out of this temporary module,
            # so converting the decoder activation dtype cannot cast the factors.
            object.__setattr__(self, "K_encoder", key_factor.encoder)
            object.__setattr__(self, "K_decoder", key_factor.decoder)
        else:
            self.using_kq_decomposition = False

        if basis_v is not None:
            self.using_v_decomposition = True
            self.rank_v = rank_v
            k = self.rank_v//self.num_key_value_heads
            value_factor = as_factor_pair(basis_v, k)
            object.__setattr__(self, "V_encoder", value_factor.encoder)
            object.__setattr__(self, "V_decoder", value_factor.decoder)
        else:
            self.using_v_decomposition = False


        self.k_proj = ori_layer.k_proj 
        self.v_proj = ori_layer.v_proj
        self.q_proj = ori_layer.q_proj
        
        self.o_proj = ori_layer.o_proj

        self._init_rope()

    def _init_rope(self):
        # Compatible with transformers 4.57+
        self.rotary_emb = LlamaRotaryEmbedding(config=self.config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            #self.logger.info(f"HIDDEN STATES SHAPE: {hidden_states.shape}")
            key_states = self.k_proj(hidden_states)
            #self.logger.info(f"KEY STATES LOW SHAPE: {key_states.shape}")
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.using_kq_decomposition:
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            key_encoder = self.K_encoder.to(key_states.device, dtype=key_states.dtype)
            key_decoder = self.K_decoder.to(key_states.device, dtype=key_states.dtype)
            key_states_low = _encode_attention_heads(key_states, key_encoder)
        else:
            key_states_low = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        if self.using_v_decomposition:
            value_states_low = value_states.view(
                bsz, q_len, self.num_key_value_heads, self.head_dim
            ).transpose(1, 2)
            value_encoder = self.V_encoder.to(value_states_low.device, dtype=value_states_low.dtype)
            value_decoder = self.V_decoder.to(value_states_low.device, dtype=value_states_low.dtype)
            value_states_low = _encode_attention_heads(value_states_low, value_encoder)
        else:
            value_states_low = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # Get cos, sin BEFORE cache update
        cos, sin = self.rotary_emb(value_states_low, position_ids)

        #note : we same KV cache before applying rope embedding in  its low dimensional form. The low dim KV are projected back and Rope is applied online
        past_key_value = getattr(self, "past_key_value", past_key_value)
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states_low, value_states_low = past_key_value.update(key_states_low, value_states_low, self.layer_idx, cache_kwargs)

        if self.using_kq_decomposition:
            key_states = _decode_attention_heads(key_states_low, key_decoder)
        else:
            key_states = key_states_low
            
        if self.using_v_decomposition:
            value_states_low = _decode_attention_heads(value_states_low, value_decoder)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states_low = repeat_kv(value_states_low, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask
        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states_low)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                    f" {attn_output.size()}"
                )

        attn_output = attn_output.transpose(1, 2).contiguous()


        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
    
class LlamaStiefAttention_train(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, basis_kq, rank_kq, basis_v, rank_v, ori_layer, config: LlamaConfig, layer_idx: int | None = None, logger=None, head_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
                "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = _get_llama_rope_theta(config)
        self.is_causal = True
        #self.logger = logger

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        # assert self.num_key_value_heads == self.num_heads #Does not support Grouped Query Attn now.
        
        if basis_kq is not None:
            self.using_kq_decomposition = True
            self.rank_kq = rank_kq
            k = self.rank_kq//self.num_key_value_heads
            self.U_keys = basis_kq[:, 0:k]
        else:
            self.using_kq_decomposition = False

        if basis_v is not None:
            self.using_v_decomposition = True
            self.rank_v = rank_v
            k = self.rank_v//self.num_key_value_heads
            self.U_values = basis_v[:, 0:k]
            self.head_idx = head_idx
        else:
            self.using_v_decomposition = False


        self.k_proj = ori_layer.k_proj 
        self.v_proj = ori_layer.v_proj
        self.q_proj = ori_layer.q_proj
        
        self.o_proj = ori_layer.o_proj

        self._init_rope()

    def _init_rope(self):
        # Compatible with transformers 4.57+
        self.rotary_emb = LlamaRotaryEmbedding(config=self.config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            #self.logger.info(f"HIDDEN STATES SHAPE: {hidden_states.shape}")
            key_states = self.k_proj(hidden_states)
            #self.logger.info(f"KEY STATES LOW SHAPE: {key_states.shape}")
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.using_kq_decomposition:
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            self.U_keys = self.U_keys.to(key_states.device, dtype=key_states.dtype)
            key_states_low = torch.matmul(key_states, self.U_keys)
        else:
            key_states_low = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        if self.using_v_decomposition:
            value_states_low = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            self.U_values = self.U_values.to(value_states_low.device, dtype=value_states_low.dtype)

            U_t = self.U_values.transpose(0, 1)
            
            # Compress and decompress selected head
            value_head_compressed = torch.matmul(value_states_low[:, :, self.head_idx, :], self.U_values)
            value_head_decompressed = torch.matmul(value_head_compressed, U_t)
            
            # Build new tensor 
            if self.head_idx == 0:
                value_states_low = torch.cat([
                    value_head_decompressed.unsqueeze(2),
                    value_states_low[:, :, 1:, :]
                ], dim=2)
            elif self.head_idx == self.num_key_value_heads - 1:
                value_states_low = torch.cat([
                    value_states_low[:, :, :self.head_idx, :],
                    value_head_decompressed.unsqueeze(2)
                ], dim=2)
            else:
                value_states_low = torch.cat([
                    value_states_low[:, :, :self.head_idx, :],
                    value_head_decompressed.unsqueeze(2),
                    value_states_low[:, :, self.head_idx+1:, :]
                ], dim=2)
            
            value_states_low = value_states_low.transpose(1, 2)
        else:
            value_states_low = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.using_kq_decomposition:
            key_states = torch.matmul(key_states_low, self.U_keys.t())
        else:
            key_states = key_states_low

        cos, sin = self.rotary_emb(value_states_low, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states_low = repeat_kv(value_states_low, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask
        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states_low)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                    f" {attn_output.size()}"
                )

        attn_output = attn_output.transpose(1, 2).contiguous()


        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
    
class LlamaStiefAttnDecoderLayer(nn.Module):
    def __init__(self, 
                 ori_layer,
                 args,
                 basis_kq,
                 rank_kq,
                 basis_v,
                 rank_v,
                 config: LlamaConfig, 
                 layer_idx: int,
                 logger=None,
                 is_training_value_head=False,
                 head_idx=None):
        super().__init__()
        self.hidden_size = config.hidden_size

        # self.self_attn = LLAMA_ATTENTION_CLASSES[config._attn_implementation](config=config, layer_idx=layer_idx)
        if is_training_value_head:
            self.self_attn = LlamaStiefAttention_train(basis_kq, rank_kq, basis_v, rank_v, ori_layer.self_attn, config=config, layer_idx=layer_idx, logger=logger, head_idx=head_idx)
        else:
            self.self_attn = LlamaStiefAttention(basis_kq, rank_kq, basis_v, rank_v, ori_layer.self_attn, config=config, layer_idx=layer_idx, logger=logger)


        # self.mlp = LlamaMLP(config)
        self.mlp = ori_layer.mlp
        # self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = ori_layer.input_layernorm
        # self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = ori_layer.post_attention_layernorm

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.FloatTensor, tuple[torch.FloatTensor, torch.FloatTensor] | None]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*):
                attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,
                query_sequence_length, key_sequence_length)` if default attention is used.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            , stacklevel=2)

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs
  

# ============================================================================
# QWEN3 DECOMPOSITION MODULES
# ============================================================================



def _get_qwen3_rope_theta(config):
    """
    Get rope_theta from Qwen3Config, compatible with transformers 4.x and 5.x.
    
    In transformers 5.x, rope_theta may not be a direct attribute.
    """
    # Try direct attribute first (transformers 4.x)
    if hasattr(config, 'rope_theta') and config.rope_theta is not None:
        return config.rope_theta
    
    # Try rope_scaling dict (some versions store it there)
    if hasattr(config, 'rope_scaling') and config.rope_scaling is not None:
        if isinstance(config.rope_scaling, dict):
            if 'rope_theta' in config.rope_scaling:
                return config.rope_scaling['rope_theta']
            if 'base' in config.rope_scaling:
                return config.rope_scaling['base']
    
    # Default value for Qwen3 models
    return 1000000.0

def _init_rope_qwen3(module, config):
    """Initialize RoPE embeddings for Qwen3, compatible with transformers 4.57+ and 5.x"""
    module.rotary_emb = Qwen3RotaryEmbedding(config=config)


class Qwen3EigenAttention(nn.Module):
    """Qwen3 attention with basis-based K/V decomposition for training."""

    def __init__(self, basis_kq, rank_kq, basis_v, rank_v, ori_layer, config: Qwen3Config, layer_idx: int | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, 'head_dim', self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = _get_qwen3_rope_theta(config)  # Use helper function
        self.is_causal = True

        self.rank_kq = rank_kq
        self.rank_v = rank_v
        bias = getattr(config, 'attention_bias', True)

        org_weight_k = ori_layer.k_proj.weight
        org_bias_k = ori_layer.k_proj.bias
        basis_device = org_weight_k.device
        basis_dtype = org_weight_k.dtype
        basis_kq = basis_kq.to(device=basis_device, dtype=basis_dtype)
        basis_v = basis_v.to(device=basis_device, dtype=basis_dtype)

        k = self.rank_kq // self.num_key_value_heads
        self.k_proj_low = torch.nn.Linear(self.hidden_size, self.rank_kq, bias=bias)
        self.k_proj_up = torch.nn.Linear(k, self.head_dim, bias=False)
        
        self.q_proj = ori_layer.q_proj

        u = basis_kq[:, 0:k]
        for i in range(self.num_key_value_heads):
            self.k_proj_low.weight.data[i*k:(i+1)*k, :] = torch.matmul(u.t(), org_weight_k[i*self.head_dim:(i+1)*self.head_dim, :])
            if bias and org_bias_k is not None:
                self.k_proj_low.bias.data[i*k:(i+1)*k] = torch.matmul(u.t(), org_bias_k[i*self.head_dim:(i+1)*self.head_dim]) 

        self.k_proj_up.weight.data = u.contiguous()
        
        org_weight_v = ori_layer.v_proj.weight
        org_bias_v = ori_layer.v_proj.bias

        k = self.rank_v // self.num_key_value_heads
        self.v_proj_low = torch.nn.Linear(self.hidden_size, self.rank_v, bias=bias)
        
        for i in range(self.num_key_value_heads):
            u = basis_v[i][:, 0:k]
            self.v_proj_low.weight.data[i*k:(i+1)*k, :] = torch.matmul(u.t(), org_weight_v[i*self.head_dim:(i+1)*self.head_dim, :])
            if bias and org_bias_v is not None:
                self.v_proj_low.bias.data[i*k:(i+1)*k] = torch.matmul(u.t(), org_bias_v[i*self.head_dim:(i+1)*self.head_dim])

        o_bias = ori_layer.o_proj.bias is not None
        self.o_proj_up = torch.nn.Linear(k * self.num_heads, self.hidden_size, bias=o_bias)
        org_weight_out = ori_layer.o_proj.weight
        org_bias_out = ori_layer.o_proj.bias

        k = self.rank_v // self.num_key_value_heads
        for i in range(self.num_key_value_heads):
            u = basis_v[i][:, 0:k]
            for j in range(self.num_key_value_groups):
                idx = i * self.num_key_value_groups + j
                self.o_proj_up.weight.data[:, idx*k:(idx+1)*k] = torch.matmul(org_weight_out[:, self.head_dim*idx:(idx+1)*self.head_dim], u)
        if o_bias:
            self.o_proj_up.bias = org_bias_out

        # QK normalization (Qwen3-specific)
        self.q_norm = ori_layer.q_norm if hasattr(ori_layer, 'q_norm') else None
        self.k_norm = ori_layer.k_norm if hasattr(ori_layer, 'k_norm') else None

        self._init_rope()

    def _init_rope(self):
        # Compatible with transformers 4.57+
        self.rotary_emb = Qwen3RotaryEmbedding(config=self.config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states_low = self.k_proj_low(hidden_states)
        value_states_low = self.v_proj_low(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            query_states = self.q_norm(query_states)
        query_states = query_states.transpose(1, 2)
        key_states_low = key_states_low.view(bsz, q_len, self.num_key_value_heads, self.rank_kq // self.num_key_value_heads).transpose(1, 2)
        value_states_low = value_states_low.view(bsz, q_len, self.num_key_value_heads, self.rank_v // self.num_key_value_heads).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states_low, position_ids)
        past_key_value = getattr(self, "past_key_value", past_key_value)
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states_low, value_states_low = past_key_value.update(key_states_low, value_states_low, self.layer_idx, cache_kwargs)

        key_states = self.k_proj_up(key_states_low)
        if self.k_norm is not None:
            key_states = self.k_norm(key_states.transpose(1, 2)).transpose(1, 2)

        query_states, key_states = qwen3_apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = qwen3_repeat_kv(key_states, self.num_key_value_groups)
        value_states_low = qwen3_repeat_kv(value_states_low, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states_low)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.rank_v // self.num_key_value_heads):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.rank_v // self.num_key_value_heads)}, "
                f"but is {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * (self.rank_v // self.num_key_value_heads))
        attn_output = self.o_proj_up(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class Qwen3EigenAttnDecoderLayer(nn.Module):
    def __init__(self, ori_layer, args, basis_kq, rank_kq, basis_v, rank_v, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3EigenAttention(basis_kq, rank_kq, basis_v, rank_v, ori_layer.self_attn, config=config, layer_idx=layer_idx)

        self.mlp = ori_layer.mlp
        self.input_layernorm = ori_layer.input_layernorm
        self.post_attention_layernorm = ori_layer.post_attention_layernorm

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.FloatTensor, tuple[torch.FloatTensor, torch.FloatTensor] | None]:
        if "padding_mask" in kwargs:
            warnings.warn("Passing `padding_mask` is deprecated.", stacklevel=2)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        
        return outputs


class Qwen3StiefAttention(nn.Module):
    """Qwen3 stief attention for training with learned bases."""

    def __init__(self, basis_kq, rank_kq, basis_v, rank_v, ori_layer, config: Qwen3Config, layer_idx: int | None = None, logger=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, 'head_dim', self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = _get_qwen3_rope_theta(config)  # Use helper function
        self.is_causal = True

        if basis_kq is not None:
            self.using_kq_decomposition = True
            self.rank_kq = rank_kq
            k = self.rank_kq // self.num_key_value_heads
            key_factor = as_factor_pair(basis_kq, k)
            # Keep externally owned optimizer parameters out of this temporary module,
            # so converting the decoder activation dtype cannot cast the factors.
            object.__setattr__(self, "K_encoder", key_factor.encoder)
            object.__setattr__(self, "K_decoder", key_factor.decoder)
        else:
            self.using_kq_decomposition = False

        if basis_v is not None:
            self.using_v_decomposition = True
            self.rank_v = rank_v
            k = self.rank_v // self.num_key_value_heads
            value_factor = as_factor_pair(basis_v, k)
            object.__setattr__(self, "V_encoder", value_factor.encoder)
            object.__setattr__(self, "V_decoder", value_factor.decoder)
        else:
            self.using_v_decomposition = False

        self.k_proj = ori_layer.k_proj 
        self.v_proj = ori_layer.v_proj
        self.q_proj = ori_layer.q_proj
        self.o_proj = ori_layer.o_proj

        # QK normalization (Qwen3-specific)
        self.q_norm = ori_layer.q_norm if hasattr(ori_layer, 'q_norm') else None
        self.k_norm = ori_layer.k_norm if hasattr(ori_layer, 'k_norm') else None

        self._init_rope()

    def _init_rope(self):
        # Compatible with transformers 4.57+
        self.rotary_emb = Qwen3RotaryEmbedding(config=self.config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            query_states = self.q_norm(query_states)
        query_states = query_states.transpose(1, 2)

        if self.using_kq_decomposition:
            # Match the exported StiefAttn model: project raw key states to the
            # low-rank cache space first, then apply k_norm after reconstruction.
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            key_dtype = key_states.dtype
            key_encoder = self.K_encoder.to(key_states.device, dtype=torch.float32)
            key_decoder = self.K_decoder.to(key_states.device, dtype=torch.float32)
            key_states_low = _encode_attention_heads(key_states.float(), key_encoder).to(key_dtype)
        else:
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            if self.k_norm is not None:
                key_states = self.k_norm(key_states)
            key_states = key_states.transpose(1, 2)
            key_states_low = key_states
        
        if self.using_v_decomposition:
            value_states_low = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_dtype = value_states_low.dtype
            value_encoder = self.V_encoder.to(value_states_low.device, dtype=torch.float32)
            value_decoder = self.V_decoder.to(value_states_low.device, dtype=torch.float32)
            value_states_low = _encode_attention_heads(value_states_low.float(), value_encoder).to(value_dtype)
        else:
            value_states_low = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # Get cos, sin BEFORE cache update
        cos, sin = self.rotary_emb(value_states_low, position_ids)
        
        past_key_value = getattr(self, "past_key_value", past_key_value)
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states_low, value_states_low = past_key_value.update(
                key_states_low, value_states_low, self.layer_idx, cache_kwargs
            )

        if self.using_kq_decomposition:
            key_dtype = key_states_low.dtype
            key_states = _decode_attention_heads(key_states_low.float(), key_decoder).to(key_dtype)
            if self.k_norm is not None:
                key_states = self.k_norm(key_states.transpose(1, 2)).transpose(1, 2)
        else:
            key_states = key_states_low

        if self.using_v_decomposition:
            value_dtype = value_states_low.dtype
            value_states_low = _decode_attention_heads(value_states_low.float(), value_decoder).to(value_dtype)

        query_states, key_states = qwen3_apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = qwen3_repeat_kv(key_states, self.num_key_value_groups)
        value_states_low = qwen3_repeat_kv(value_states_low, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states_low)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class Qwen3StiefAttnDecoderLayer(nn.Module):
    def __init__(self, ori_layer, args, basis_kq, rank_kq, basis_v, rank_v, config: Qwen3Config, layer_idx: int, logger=None, is_training_value_head=False, head_idx=None):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3StiefAttention(basis_kq, rank_kq, basis_v, rank_v, ori_layer.self_attn, config=config, layer_idx=layer_idx, logger=logger)

        self.mlp = ori_layer.mlp
        self.input_layernorm = ori_layer.input_layernorm
        self.post_attention_layernorm = ori_layer.post_attention_layernorm

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.FloatTensor, tuple[torch.FloatTensor, torch.FloatTensor] | None]:
        if "padding_mask" in kwargs:
            warnings.warn("Passing `padding_mask` is deprecated.", stacklevel=2)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        
        return outputs


# ============================================================================
# PHI-3 / PHI-4 DECOMPOSITION MODULES
# ============================================================================

class Phi3StiefAttention(nn.Module):
    """Phi-3 attention used only while optimizing decoder-output factors."""

    def __init__(self, basis_kq, rank_kq, basis_v, rank_v, ori_layer, config, layer_idx):
        super().__init__()
        from aftermath_kv.models.attention_layout import materialize_qkv

        self.config = config
        self.layer_idx = layer_idx
        self.rank_kq = int(rank_kq)
        self.rank_v = int(rank_v)
        self.num_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = int(getattr(config, "head_dim", config.hidden_size // self.num_heads))
        self.attention_dropout = float(config.attention_dropout)
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        self.q_proj, self.k_proj, self.v_proj = materialize_qkv(ori_layer)
        self.o_proj = ori_layer.o_proj
        self.using_kq_decomposition = basis_kq is not None
        self.using_v_decomposition = basis_v is not None
        if self.using_kq_decomposition:
            pair = as_factor_pair(basis_kq, rank_kq // self.num_key_value_heads)
            object.__setattr__(self, "K_encoder", pair.encoder)
            object.__setattr__(self, "K_decoder", pair.decoder)
        if self.using_v_decomposition:
            pair = as_factor_pair(basis_v, rank_v // self.num_key_value_heads)
            object.__setattr__(self, "V_encoder", pair.encoder)
            object.__setattr__(self, "V_decoder", pair.decoder)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        del kwargs
        from transformers.models.phi3.modeling_phi3 import apply_rotary_pos_emb, repeat_kv

        batch, length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if self.using_kq_decomposition:
            dtype = key.dtype
            encoder = self.K_encoder.to(key.device, dtype=torch.float32)
            decoder = self.K_decoder.to(key.device, dtype=torch.float32)
            key = _decode_attention_heads(_encode_attention_heads(key.float(), encoder), decoder).to(dtype)
        if self.using_v_decomposition:
            dtype = value.dtype
            encoder = self.V_encoder.to(value.device, dtype=torch.float32)
            decoder = self.V_decoder.to(value.device, dtype=torch.float32)
            value = _decode_attention_heads(_encode_attention_heads(value.float(), encoder), decoder).to(dtype)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        output, weights = attention_forward(
            query,
            key,
            value,
            attention_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.scaling,
            implementation="sdpa",
            output_attentions=False,
        )
        output = output.transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(output.contiguous()), weights


class Phi3StiefAttnDecoderLayer(nn.Module):
    """Exact Phi-3 decoder shell with replaceable K/V reconstruction factors."""

    def __init__(self, ori_layer, args, basis_kq, rank_kq, basis_v, rank_v,
                 config, layer_idx, logger=None, is_training_value_head=False, head_idx=None):
        super().__init__()
        del args, logger, is_training_value_head, head_idx
        self.self_attn = Phi3StiefAttention(
            basis_kq, rank_kq, basis_v, rank_v, ori_layer.self_attn, config, layer_idx
        )
        self.mlp = ori_layer.mlp
        self.input_layernorm = ori_layer.input_layernorm
        self.post_attention_layernorm = ori_layer.post_attention_layernorm
        self.resid_attn_dropout = ori_layer.resid_attn_dropout
        self.resid_mlp_dropout = ori_layer.resid_mlp_dropout

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                position_embeddings=None, **kwargs):
        del position_ids
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states, position_embeddings, attention_mask=attention_mask, **kwargs
        )
        hidden_states = residual + self.resid_attn_dropout(hidden_states)
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + self.resid_mlp_dropout(hidden_states)
