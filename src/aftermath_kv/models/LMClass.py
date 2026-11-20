from collections.abc import Iterable

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.models.models_utils import BaseLM


class LMClass(BaseLM):
    def __init__(self, args):
        super().__init__()
        self._rank = 0
        self._world_size = 1
        self.args = args
        self._device = torch.device(f"cuda:{getattr(args, 'device', 0)}" if torch.cuda.is_available() else "cpu")
        self.model_name = args.model
        self.batch_size_per_gpu = args.batch_size_model
        dtype_name = getattr(args, "dtype", "float16")
        try:
            self.torch_dtype = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }[dtype_name]
        except KeyError as error:
            raise ValueError(f"Unsupported model dtype {dtype_name!r}") from error

        revision = getattr(args, "revision", None)
        self.model_config = args.model

        config = AutoConfig.from_pretrained(
            args.model, attn_implementation=args.attn_implementation, cache_dir=args.cache_dir,
            revision=revision,
        )
        config.use_cache = False
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model, use_fast=False, legacy=False, cache_dir=args.cache_dir,
            revision=revision,
        )
        
        if getattr(args, "load_low_rank", False):
            from aftermath_kv.artifacts import load_rank_config
            from aftermath_kv.runtime.loading import load_low_rank_model

            rank_config = load_rank_config(args.save_dir)
            if rank_config is None:
                raise ValueError(f"No rank configuration found in {args.save_dir}")
            self.model = load_low_rank_model(
                args.save_dir,
                config=config,
                rank_config=rank_config,
                device_map="cpu",
                torch_dtype=self.torch_dtype,
                cache_dir=args.cache_dir,
            )

            if getattr(args, "load_peft_model", False):
                self.model = PeftModel.from_pretrained(self.model, args.peft_model_path)
                self.model = self.model.model
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                args.model, 
                config=config, 
                device_map="cpu",
                torch_dtype=self.torch_dtype,
                cache_dir=args.cache_dir,
                revision=revision,
            )

        self.seqlen = self.model.config.max_position_embeddings
        self.model.eval()
        self.vocab_size = self.tokenizer.vocab_size
        print("vocab size: ", self.vocab_size)

    # ========== Required abstract method implementations ==========
    
    @property
    def eot_token_id(self):
        """End of text token id."""
        if self.tokenizer.eos_token_id is not None:
            return self.tokenizer.eos_token_id
        return self.tokenizer.pad_token_id
    
    @property
    def max_length(self):
        """Maximum sequence length."""
        return self.seqlen
    
    @property
    def max_gen_toks(self):
        """Maximum tokens to generate."""
        return 256
    
    @property
    def batch_size(self):
        """Batch size for evaluation."""
        return self.batch_size_per_gpu
    
    @property
    def device(self):
        """Device to run on."""
        return self._device

    def get_layer_device(self, layer_idx: int) -> torch.device:
        """Return the device currently owning a decoder layer."""
        layer = self.model.model.layers[layer_idx]
        return next(layer.parameters()).device
    
    def tok_encode(self, string: str) -> list[int]:
        """Encode a string to token ids."""
        return self.tokenizer.encode(string, add_special_tokens=False)
    
    def tok_decode(self, tokens: Iterable[int], skip_special_tokens: bool = True) -> str:
        """Decode token ids to string."""
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)
    
    def tok_batch_encode(
        self,
        strings: list[str],
        left_truncate_len: int = None,
        truncation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch encode strings with padding."""
        encoding = self.tokenizer(
            strings,
            padding="longest",
            truncation=truncation,
            max_length=left_truncate_len,
            return_tensors="pt",
        )
        return encoding.input_ids, encoding.attention_mask
    
    def _model_call(self, inps: torch.Tensor) -> torch.Tensor:
        """
        Run model forward pass.
        
        Args:
            inps: Input tensor of shape [batch, sequence]
            
        Returns:
            Logits tensor of shape [batch, sequence, vocab]
        """
        with torch.no_grad():
            return self.model(inps)[0]
    
    def _model_generate(
        self,
        context: torch.Tensor,
        max_length: int = None,
        eos_token_id: int = None,
        attention_mask: torch.Tensor = None,
        stop: list[str] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Generate tokens from the model.
        
        Args:
            context: Input context tensor
            max_length: Maximum generation length
            eos_token_id: End of sequence token id
            attention_mask: Attention mask
            stop: Stop sequences (not used in basic generation)
            **kwargs: Additional generation arguments
            
        Returns:
            Generated token ids
        """
        if eos_token_id is None:
            eos_token_id = self.eot_token_id
            
        generation_kwargs = {
            "do_sample": False,
            "max_length": max_length,
            "eos_token_id": eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id or eos_token_id,
        }
        generation_kwargs.update(kwargs)
        
        if attention_mask is not None:
            generation_kwargs["attention_mask"] = attention_mask
            
        with torch.no_grad():
            return self.model.generate(context, **generation_kwargs)
