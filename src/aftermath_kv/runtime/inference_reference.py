"""Teacher-forced oracle for the independently installed PALU inference engine.

Run using the training environment; the engine environment never imports our
Transformers model implementation. Generated logits are diagnostic artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig

from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.runtime.loading import load_palu_model


def tiny_fixture(path: Path, family: str) -> None:
    """Generate a download-free fixture using the training environment only."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import LlamaConfig, PreTrainedTokenizerFast, Qwen3Config

    from aftermath_kv.models.modeling_llama_palu import LlamaPaluForCausalLM
    from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM

    torch.manual_seed(1373)
    config_cls = Qwen3Config if family == "qwen3" else LlamaConfig
    config = config_cls(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
    )
    palu = {"method": "palu", "layers": [{"k": [40], "v": [56]}, {"k": [48], "v": [64]}]}
    cls = Qwen3PaluForCausalLM if family == "qwen3" else LlamaPaluForCausalLM
    model = cls(config, palu_config=palu).half().eval()
    model.save_pretrained(path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"<unk>": 0, "<bos>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 64)}},
                unk_token="<unk>",
            )
        ),
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    tokenizer.backend_tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.save_pretrained(path)
    (path / "palu_config.json").write_text(json.dumps(palu))


@torch.inference_mode()
def run(
    checkpoint: Path,
    request: Path,
    output: Path,
    *,
    all_uncached_steps: bool = False,
    attention_implementation: str = "sdpa",
    skip_uncached: bool = False,
) -> None:
    if skip_uncached and all_uncached_steps:
        raise ValueError("Cannot request and skip uncached diagnostics together")
    cases = torch.load(request, map_location="cpu", weights_only=True)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    model = (
        load_palu_model(
            str(checkpoint),
            config=config,
            palu_config=load_palu_config(checkpoint),
            dtype="auto",
            attn_implementation=attention_implementation,
        )
        .to("cuda")
        .eval()
    )
    reports = []
    for case in cases:
        prompt = torch.tensor([case["prompt_ids"]], device="cuda")
        generated = case["generated_ids"]
        logits = []
        chunks = case.get("prefill_chunks", [prompt.shape[1]])
        if not chunks or any(n < 1 for n in chunks) or sum(chunks) != prompt.shape[1]:
            raise ValueError("Invalid prefill chunk schedule")
        cache = None
        start = 0
        for count in chunks:
            result = model(
                prompt[:, start : start + count], past_key_values=cache, use_cache=True,
                **({"logits_to_keep": 1} if skip_uncached else {}),
            )
            cache = result.past_key_values
            start += count
        logits.append(result.logits[0, -1].float().cpu())
        for token in generated[:-1]:
            result = model(
                torch.tensor([[token]], device="cuda"), past_key_values=cache, use_cache=True
            )
            cache = result.past_key_values
            logits.append(result.logits[0, -1].float().cpu())
        uncached = {}
        indices = [] if skip_uncached else (
            range(len(generated))
            if all_uncached_steps
            else sorted({0, len(generated) // 2, len(generated) - 1})
        )
        for index in indices:
            prefix = torch.tensor([case["prompt_ids"] + generated[:index]], device="cuda")
            uncached[index] = model(prefix, use_cache=False).logits[0, -1].float().cpu()
        reports.append({"cached_logits": torch.stack(logits), "uncached_logits": uncached})
    torch.save(reports, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tiny-fixture", type=Path)
    parser.add_argument("--family", choices=["qwen3", "llama"], default="qwen3")
    parser.add_argument("--all-uncached-steps", action="store_true")
    parser.add_argument("--skip-uncached", action="store_true",
                        help="Skip expensive full-prefix diagnostics; keep all cached logits")
    args = parser.parse_args()
    if args.tiny_fixture:
        tiny_fixture(args.tiny_fixture, args.family)
    elif args.checkpoint and args.request and args.output:
        run(args.checkpoint, args.request, args.output, all_uncached_steps=args.all_uncached_steps,
            skip_uncached=args.skip_uncached)
    else:
        parser.error("Provide --tiny-fixture or --checkpoint, --request and --output")


if __name__ == "__main__":
    main()
