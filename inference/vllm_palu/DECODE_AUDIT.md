# Real-checkpoint decode audit

Local audit of Qwen3-8B AfterMath, ratio 0.7, immutable bundle
`bb1c0dbb22a9ce263b5c8877638741c53f28ea4cd1a1d9b96588a2f8ffed9613`.
Checkpoint hashes were verified. GPU: RTX 5090; training runtime: PyTorch
2.7.1+cu128. The saved vLLM logits came from RTX PRO 6000 Blackwell,
PyTorch 2.13.0, Triton 3.7.1. Local standalone kernel tests use the training
environment's Triton, not the full pinned vLLM engine.

## Findings at prefix length 1025

Cached versus uncached Transformers logit relative L2:

| Control | Error |
|---|---:|
| AfterMath, FP16, repetitive synthetic prompt | 1.60885% |
| AfterMath, entire model FP32, same stored weights | 0.003018% |
| AfterMath, MLP FP32 only | 2.48999% |
| AfterMath, attention FP32 with FP16 cache | 1.70724% |
| Native Qwen3-8B, FP16, same synthetic prefix | 3.67962% |
| AfterMath, FP16, varied README text | 0.35627% |
| Native Qwen3-8B, FP16, varied README text | 0.22369% |

Varied-text controls replace the prompt but retain the saved first continuation
token. They test teacher-forced numerical consistency, not free generation or
benchmark quality. The source synthetic generation repeats a ten-token phrase.
Models were staged one whole decoder layer at a time on GPU to avoid disturbing
another GPU workload. All attention computations still ran on GPU.

At identical real layer inputs (layers 0, 17, 20, 24, 35), Triton latent-attention
outputs differed from the independent FP32-accumulating reference by
0.0109–0.0197%. Unsplit decode showed similarly small errors. Folded outputs
differed from HF full attention by 0.0232–0.0363%. No structural kernel error
was found at this probe. This does not certify all ranks, positions, or batching.

## Interpretation and next gate

The reference also disagrees with itself, and selective precision changes did
not solve that discrepancy. Do not adopt them as production fixes or increase
the 1% acceptance threshold. Evidence supports prompt-dependent FP16 numerical
amplification; it does not rule out another full-engine defect on Blackwell.

Keep the repetitive prompt as a separately reported stress test. Use
`palu-vllm validate --text-file <varied-text-file>` for additional real-model
validation, preserving the existing gate. README text is a quick diagnostic,
not a substitute for held-out data, long contexts, multiple prompts, or quality
evaluation. Full-engine validation and chunked-prefill capture alignment remain
outstanding. No production attention kernel or checkpoint was changed.
