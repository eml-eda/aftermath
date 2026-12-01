# Method and protocol boundaries

AfterMath is the decoder-output-refined grouped-factor method implemented in
`aftermath_kv`. MLP+QR and DirectQR are separate controls implemented by the
`learned_qr` adapter. PALU is an attributed baseline and the initialization
for AfterMath.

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
| Main short profiles | Qwen: 50 steps, LR 3e-4, batch 1; Llama/Phi: 64 steps, LR 1e-5, batch 4 |
| Phi extra seeds | Seeds 2/3 for PALU/ReCalKV/AfterMath at 0.6–0.9, excluding PIQA; other cells seed 1 |
| Earlier three-seed overview | Separate configs and seed aggregation; not interchangeable with seed-1 recipes |
| Eigen fixed epsilon | Original decoder-error threshold, achieved cache ratio varies |
| Eigen matched ratio | Search the error threshold; no uniform-rank fallback if budget is unreachable |
| Qwen3-32B declared precision cells | PIQA BF16; ReCalKV 0.9 HellaSwag/MMLU BF16; other tasks FP16. Manifest records every exception |
| Qwen3-8B/Phi LongBench | Standard 2K update length, seed 2 |
| Qwen3-32B matched LongBench | 8K update length; not the 2K short-benchmark profile |
| RULER pilot | 13 tasks, only 10 samples/task/length, data seed 42, four lengths |
| Final RULER 32K | Qwen3-32B, 100 paired samples/task, calibration seed 2, ratio 0.7; official partial-credit scoring and task-level rounding |
| Quantization | 3/4-bit per-token quality simulation and packing checks, no kernel-speed claim |
| Token eviction | Layer-shared SnapKV adaptation, prompt-cache byte budget vs native FP16 |
| Decode speed | Attention-module microbenchmark, not full-model generation throughput |

Cache ratios denote **retained** activation elements; 0.7 means 70% retained,
30% removed. Quantized byte budgets additionally include bitwidth, scales,
padding and metadata. Mean token cosine changes are absolute, not percentages.
LongBench scores are reported on the conventional 0–100 scale (raw scores ×100).
Do not average incomplete task coverage into a complete benchmark score.

See `aftermath-paper list` for pinned protocol metadata. Pretrained compressed
checkpoints and token archives are currently regenerated from the recipes.

## Objective ablation

Attention and decoder arms start from identical tensors/ranks and use identical
minibatch orders and step budgets. Both minimize token-wise LN-MSE (no affine
parameters, epsilon 1e-5); only the training tap changes. The common strict
decoder-output gate uses all 256 update windows, never held-out evaluation data.
Save both final candidates and selected parameters. Compare local validation
preservation separately from fully propagated WikiText-2/C4 test perplexity:
decoder fitting is not assumed to win every dataset or model.

Forward-only controls replay attention-based selection, the decoder arm's common
mask, and a fresh decoder gate. Fresh windows exclude all original calibration
and update intervals and each other; different random seeds alone are not proof
of disjointness. Such controls require verified parent-data provenance.

## Reporting

HellaSwag and MMLU use raw accuracy; PIQA uses normalized accuracy. Export task
means, SDs, and actual/expected seed counts. Validate explicit task-level dtype
exceptions rather than pooling undeclared precision cohorts. RULER's final macro
uses all 13 official task scores, each rounded to two decimals on the 0–100 scale.
CSV/JSON and numerical table exports are included; plotting code is not.
