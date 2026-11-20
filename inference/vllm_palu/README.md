# Optional PALU / AfterMath vLLM runtime

This separately locked package is **not required** for calibration, short-task
or LongBench evaluation. Keep its environment separate from the root project.
It exports retained grouped-factor checkpoints; it never retrains or decomposes
them. PALU and AfterMath use the same inference code.

The implementation supports a single NVIDIA GPU, Qwen3/Llama grouped latent
caches and checkpoint-matched FP16/BF16. Phi, reordered ReCalKV heads, cache
quantization, sliding windows and tensor parallelism are outside this backend's
supported scope. The Transformers runtime has different capabilities.

## Setup and numerical gate

From the repository root:

```bash
uv sync --locked --project inference/vllm_palu
CUDA_VISIBLE_DEVICES=0 uv run --project inference/vllm_palu --no-sync palu-vllm doctor \
  --output artifacts/inference/doctor.json

uv run --project inference/vllm_palu --no-sync palu-vllm export \
  --checkpoint PATH_TO_RETAINED_PALU_MODEL \
  --output artifacts/inference/bundles/palu
CUDA_VISIBLE_DEVICES=0 uv run --project inference/vllm_palu --no-sync palu-vllm validate \
  --model artifacts/inference/bundles/palu \
  --reference-python /absolute/path/to/training/environment/bin/python \
  --output artifacts/inference/validation.json --backend sdpa
```

The reference interpreter must have the **release** root package installed.
Source scripts from the retired flat layout are not required. Validation
compares cached and uncached logits on identical prefixes. Synthetic prompts
are a smoke test, not evidence of perplexity preservation; supply held-out
tokens with `--tokens` for a real-model numerical check.

The default backend is SDPA. Experimental Triton modes are explicit CLI choices,
with distinct identities and validation requirements; an accurate SDPA result
does not validate a Triton speed claim. See `palu-vllm validate --help`.
The independent Triton paths reconstruct key tiles, apply normalization/RoPE,
and accumulate latent values. Inspect `DECODE_AUDIT.md` and run the target-GPU
numerical gates before timing any experimental backend.

## Matched comparisons

```bash
uv run --project inference/vllm_palu --no-sync palu-vllm prepare \
  --palu-root PATH_TO_PALU_MODELS --palu-plus-plus-root PATH_TO_PALU_PLUS_PLUS_MODELS \
  --ratios 0.9 0.8 0.7 0.6 --output artifacts/inference/comparison

CUDA_VISIBLE_DEVICES=0 uv run --project inference/vllm_palu --no-sync palu-vllm validate-campaign \
  --config artifacts/inference/comparison/benchmark.toml \
  --reference-python /absolute/path/to/training/environment/bin/python
CUDA_VISIBLE_DEVICES=0 uv run --project inference/vllm_palu --no-sync palu-vllm benchmark \
  --config artifacts/inference/comparison/benchmark.toml --dry-run
```

Inspect the generated config and remove `--dry-run` to time it. Use one
uncontended GPU and a different output root for each numerical/backend policy.
A missing or failed correctness gate must not be presented as a speedup.
Keep checkpoint identities, input tokens, dtype, context lengths, cache budget,
graph policy and concurrency matched to the native baseline.

`palu-vllm plot --results RESULTS --output FIGURES` produces plots from successful
cells. Report failures/OOMs separately. Reserved cache-pool bytes are not occupied
bytes; attention-module timings are not end-to-end tokens/second.

## Tests

From the root project environment:

```bash
PYTHONPATH=inference/vllm_palu/src uv run --no-sync pytest tests/test_palu_inference.py
```

Real-engine tests require the separately installed vLLM environment and explicit
`-m gpu` / `-m integration` selection as appropriate. No real-model throughput
or target-GPU validation is claimed by the CPU release checks.
