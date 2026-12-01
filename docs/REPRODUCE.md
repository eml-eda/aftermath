# Reproduce the paper

Install and activate the root environment first. Launchers accept
`AFTERMATH_PYTHON=/path/to/python`. Their GPU argument sets `CUDA_VISIBLE_DEVICES`;
the process then uses logical GPU 0. Use independent output roots for independent
runs. Results, model weights, and figure-generation code are not bundled.

| Paper experiment | Recipe / entry point |
|---|---|
| Short benchmarks (Table 1 and model-wise appendix tables) | `scripts/paper/short.sh` |
| Objective comparison and selection controls (Table 2, Appendix H) | `scripts/paper/decoder_objective.sh` |
| Quantization (Table 3) | `scripts/paper/cache_composition.sh --study quantization` |
| Layer preservation (Figure 5) | `scripts/paper/layer_preservation.sh` |
| LongBench (Table 9 / Figure 6a) | Qwen3-8B LongBench profiles below |
| RULER final 32K comparison (Table 10) | `configs/paper/ruler/qwen3_32b.toml` |
| Synthetic attention timing (Figure 7) | `scripts/paper/shape_latency.sh` |
| Trained-layer timing (Table 11) | `scripts/paper/decode_latency.sh` |

The source regenerates experiments, not historical scores verbatim. Bit-identical
replay requires the original token/checkpoint manifests and compatible hardware
and software. Timing must always be measured on the target GPU.

## Data and checkpoints

Hugging Face supplies base models and WikiText-2/C4. Set `[model].cache_dir` in
configs for another cache location; accept gated-model licenses and run
`hf auth login`. Pin dataset snapshots with `AFTERMATH_WIKITEXT_REVISION` and
`AFTERMATH_C4_REVISION` when archiving a run. C4 uses the fixed 256 document IDs
and offsets in `src/aftermath_kv/resources/c4_windows.json`; when multiple cached
validation Arrow files exist, set `AFTERMATH_C4_VALIDATION_ARROW` explicitly.

Optional token materialization for one model/seed:

```bash
scripts/prepare_data.sh --config configs/models/qwen3-8b-recalkv-budget.toml \
  --seed 1 --output artifacts/data/qwen3_8b_seed1 --include-ppl
export AFTERMATH_DATA_DIR="$PWD/artifacts/data/qwen3_8b_seed1"
export AFTERMATH_PPL_INPUTS="$AFTERMATH_DATA_DIR/ppl_inputs.pt"
```

Add `--download-model` to cache weights too. Unset these variables before switching
model, seed, or data budget. Loaders validate token manifests. Evaluate an existing
PALU/AfterMath checkpoint without retraining:

```bash
aftermath-evaluate --model_path PATH_TO_CHECKPOINT --model_type palu \
  --tasks hellaswag,mmlu,piqa,wikitext2,c4 --max_length 2048 \
  --batch_size 1 --num_fewshot 0 --device 0 --dtype float16 \
  --output_path artifacts/reevaluation
```

## Short benchmarks

```bash
scripts/paper/short.sh 0 qwen3_8b --dry-run
scripts/paper/short.sh 0 qwen3_8b
scripts/paper/short.sh 1 llama3_8b
# Other main profiles: qwen3_14b, qwen3_32b, phi4_14b
python -m aftermath_kv.reporting.paper short \
  --root artifacts/paper/short/qwen3_8b --output artifacts/tables/qwen3_8b
```

Defaults run baseline, PALU, ReCalKV, AfterMath, and Eigen at retained ratios
0.9/0.8/0.7/0.6/0.5. Restrict methods with `--methods`. Resume with the same
command; keep `experiments/` and `jobs/`. A dry run downloads nothing, writes
nothing, and does not inspect a GPU. Source/recipe changes require a new root.

Main profiles use seed 1. Phi additionally runs seeds 2/3 for PALU, ReCalKV,
and AfterMath at 0.6–0.9 on HellaSwag/MMLU/WikiText-2/C4; its PIQA and 0.5 cells
remain seed 1. Qwen3-32B PIQA is explicitly BF16, as is ReCalKV 0.9 accuracy;
other cells are FP16. These declared task-level exceptions are recorded, never
silently substituted. Exported tables include each task's seed count and SD.
HellaSwag/MMLU use raw accuracy; PIQA uses normalized accuracy.

Eigen's matched-ratio threshold search differs from its fixed-epsilon curves.
The latter use `python -m aftermath_kv.campaign.eigen_epsilon --help` and
`eigen_epsilon_calibrate --help`. Never merge those two protocols.
Earlier MLP+QR/DirectQR/Matryoshka controls remain in `configs/campaigns/`;
their data/step budgets are separate from the final profiles.

## LongBench

The Qwen3-8B paper cohort uses seed 2, standard 2K refinement, all 21 tasks,
32K middle truncation, greedy generation, and task-specific output limits.
Use `scripts/paper/campaign.sh GPU longbench CONFIG`:

```bash
scripts/paper/campaign.sh 0 longbench paper/longbench/qwen3_8b_baseline.toml
scripts/paper/campaign.sh 0 longbench configs/campaigns/longbench_qwen3_8b_ratio_0_7_matched_256_palu_pair.toml
scripts/paper/campaign.sh 1 longbench configs/campaigns/longbench_qwen3_8b_ratio_0_7_matched_256_recalkv.toml
```

For 0.6/0.8, use `longbench_qwen3_8b_ratio_0_6_palu_pair_2k.toml` and
`longbench_qwen3_8b_ratio_0_6_recalkv_2k.toml`, or corresponding `0_8` files.
Run the baseline once, then export explicit roots:

```bash
python -m aftermath_kv.reporting.paper longbench --root BASELINE_CAMPAIGN \
  --root PALU_PAIR_CAMPAIGN --root RECALKV_CAMPAIGN \
  --model Qwen3-8B --output artifacts/tables/longbench
```

Qwen3-32B `matched_8k` and Phi `fixed_rope` profiles are separate exploratory
cohorts, not substitutes for the paper's Qwen3-8B protocol. Campaigns record
failures and continue independent methods; incomplete task sets have no macro.

## RULER

```bash
scripts/paper/campaign.sh 0 ruler paper/ruler/qwen3_32b.toml --dry-run
# Remove --dry-run to execute.
```

This final profile uses Qwen3-32B, ratio 0.7, calibration seed 2, 100 paired
examples per task at 32K, and all 13 tasks. The pinned official scorer provides
partial credit; each task is rounded on the 0–100 scale before macro averaging.
Data/scorer hashes and paired example identities are checked. NVIDIA's pinned
source/assets are downloaded at runtime, not vendored. This recipe covers the
final 32K comparison; it does not regenerate every length in a figure by itself.
The separate `ruler_*_pilot.toml` recipes use only 10 examples per task at four
lengths and must never share an output directory with this cohort.

## Quantization

```bash
scripts/paper/cache_composition.sh 0 aftermath --study quantization
scripts/paper/cache_composition.sh 1 recalkv --study quantization
```

Qwen3-8B, seed 1, ratios 0.5/0.6/0.7, unquantized/4-bit/3-bit, signed randomized
block-Hadamard rotation, per-token/per-latent-group asymmetric quantize/dequantize.
Report packing metadata as well as ranks/bitwidth. This is a quality simulation
plus packed-cache correctness checks, not a throughput claim. The optional
`--study eviction` is exploratory and not required for the paper.

## Layer preservation and objective comparison

```bash
scripts/paper/layer_preservation.sh \
  --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --palu PATH_TO_PARENT --ours PATH_TO_REFINED \
  --nsamples 64 --seqlen 2048 --seed 2 --dtype float16 \
  --output artifacts/preservation/qwen3_8b
```

Exports per-layer CSV/JSON and mean diagnostics. Every held-out validation
sequence is measured at every layer with native-prefix inputs. Downstream PPL
instead propagates outputs from preceding compressed layers.

Fresh paired optimization, with no private archive required:

```bash
scripts/paper/decoder_objective.sh prepare --root artifacts/objective/qwen8-seed1 \
  --profile paper/short/qwen3_8b.toml --ratio 0.7 --seed 1 --parent-seed 1
CUDA_VISIBLE_DEVICES=0 scripts/paper/decoder_objective.sh worker \
  --root artifacts/objective/qwen8-seed1 --arm attention
CUDA_VISIBLE_DEVICES=1 scripts/paper/decoder_objective.sh worker \
  --root artifacts/objective/qwen8-seed1 --arm decoder
scripts/paper/decoder_objective.sh summarize --root artifacts/objective/qwen8-seed1
CUDA_VISIBLE_DEVICES=0 scripts/paper/decoder_objective.sh controls --root artifacts/objective/qwen8-seed1
```

Run the two workers concurrently. Prepare builds an unrefined PALU parent unless
`--parent CHECKPOINT` is supplied; it is GPU work, not just data preparation.
It materializes shared tokens, matched minibatch orders, FP32 candidate and
selected states, initial tensor hashes, and independent per-dataset PPL results.
Both arms use the same decoder-output acceptance gate. `controls` does forward-only
attention-gate/common-mask replay and a fresh decoder gate on 256 mutually
disjoint training windows excluding the original calibration/update intervals.
Fresh controls require verified parent calibration provenance.

For Qwen3-8B seeds 2/3, reuse the seed-1 `parents/palu` with `--parent-seed 1`
and `--evaluation-from artifacts/objective/qwen8-seed1`. For Qwen3-14B use its
profile, ratio 0.5, seeds 1/2/3, and a fresh matching `--parent-seed` for each;
share evaluation inputs from that model's seed-1 study. Llama3-8B uses its profile,
ratio 0.7, seed 1. An optional `--summary ARCHIVED_SUMMARY.json` verifies old
parent/data hashes and published diagnostics; `--archived-refined CHECKPOINT`
adds the archived decoder reproduction check without editing it. New paired
runs are reported separately, including ties, reversals, and ungated failures.

## Decode operator timing

```bash
# Retain the trained Llama-2 allocation without running short benchmarks.
CUDA_VISIBLE_DEVICES=0 aftermath-paper short --profile paper/timing/llama2_7b.toml \
  --methods aftermath --output artifacts/paper/timing/llama2
scripts/paper/decode_latency.sh --models \
  artifacts/paper/timing/llama2/experiments/llama2_7b-seed_1-aftermath/palu/models \
  --output artifacts/latency/trained
scripts/paper/shape_latency.sh 0 --profile-sources PATH_TO_TRAINED_TIMING.json
python -m aftermath_kv.reporting.latency --kind shapes \
  --source PATH_TO_SHAPE_TIMING.json --output artifacts/tables/shape-latency
```

Trained timing uses 30–70% retained ratios and 512/4K/16K prefixes, all 32 layers,
3 rounds, 25 warmups, and 100 calls. The four synthetic geometries are Llama2-7B,
Llama2-13B, Llama3-8B, and Llama3-70B at a 16K prefix; their K/V rank split is
transferred from trained Llama2 allocations. `--paper-shapes` requires those
timing reports for an actual run; a dry-run grid alone is not measured evidence.
The pinned upstream Triton kernel is checked for tail safety and numerical
correctness. These are attention-module/operator timings, not full-model
tokens/second or long-context model-quality claims. Use an uncontended GPU.

All exporters write numerical data/tables and provenance only, not images.
Missing/failed cells remain explicit; no historical scores are packaged.
