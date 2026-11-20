# Method and protocol boundaries

AfterMath (formerly PALU++ / BeyondAttention) is the paper's decoder-output-refined
grouped-factor method. Its canonical package is `aftermath_kv`; `stief_attention`
remains an import compatibility alias. MLP+QR and DirectQR remain historical
StiefAttention controls, not aliases for AfterMath. PALU remains an attributed
baseline and the initialization for AfterMath.
The full numerical implementation is retained, including corrected Phi SDPA,
absolute cached RoPE positions, explicit Qwen head dimensions, finite-logit checks,
Accelerate offload hooks, and legacy artifact readers.

## Calibration is not evaluation

- Initialization: 256 WikiText-2 **training** windows × 1,024 tokens.
- Offline update/refinement: 256 training windows × 2,048 tokens, sampler seed
  offset 10,000. Different seeds do not prove non-overlapping windows.
- Local preservation: 64 **validation** windows × 2,048 tokens, seed 2.
- Perplexity: WikiText-2 **test**, and the fixed C4 validation windows.
- Never use held-out task scores to accept/reject a layer or select a recipe.

PALU uses activation covariance and Fisher-based rank allocation. AfterMath uses the
same initialization and rank profile, then optimizes grouped K encoder/decoder,
V encoder, folded output projection and applicable biases. Queries, norms and
MLP weights stay frozen. Training uses FP32 references/factors and native-prefix
inputs; the complete teacher decoder output propagates to the next layer. The
final layer candidate is kept only on a strict reduction in the same decoder
LN-MSE; otherwise it is rolled back. Deployment precision is lower and must be
reported separately. Decoder fitting and attention fitting have equal-step,
not necessarily equal-FLOP, budgets.

ReCalKV applies head reordering and offline covariance updates. MatryoshkaKV is
an independent native adaptation using nested orthogonal projections and
distillation. Their matched-budget runs do not duplicate the original papers'
models/data/training budgets. All comparisons must state this explicitly.

## Keep these cohorts separate

| Protocol | Important difference |
|---|---|
| Short seed-1 profiles | Qwen: 50 steps, LR 3e-4, batch 1; Llama/Phi: 64 steps, LR 1e-5, batch 4 |
| Earlier three-seed overview | Separate configs and seed aggregation; not interchangeable with seed-1 recipes |
| Eigen fixed epsilon | Original decoder-error threshold, achieved cache ratio varies |
| Eigen matched ratio | Search the error threshold; no uniform-rank fallback if budget is unreachable |
| Qwen3-32B BF16 evaluation recovery | Distinct precision cohort; do not silently replace only an inconvenient FP16 score |
| Qwen3-8B/Phi LongBench | Standard 2K update length, seed 2 |
| Qwen3-32B matched LongBench | 8K update length; not the 2K short-benchmark profile |
| RULER pilot | 13 tasks, only 10 samples/task/length, data seed 42, four lengths |
| Quantization | 3/4-bit per-token quality simulation and packing checks, no kernel-speed claim |
| Token eviction | Layer-shared SnapKV adaptation, prompt-cache byte budget vs native FP16 |
| Decode speed | Attention-module microbenchmark, not full-model generation throughput |

Cache ratios denote **retained** activation elements; 0.7 means 70% retained,
30% removed. Quantized byte budgets additionally include bitwidth, scales,
padding and metadata. Mean token cosine changes are absolute, not percentages.
LongBench scores are reported on the conventional 0–100 scale (raw scores ×100).
Do not average incomplete task coverage into a complete benchmark score.

See `aftermath-paper list` for pinned protocol metadata. Final publication scope and
downloadable token/checkpoint manifests still require maintainer confirmation.
