# Reproduction commands

Install the root project first and activate its environment. Every launcher
accepts `AFTERMATH_PYTHON=/absolute/path/to/python` if you do not use `.venv`.
The GPU argument sets `CUDA_VISIBLE_DEVICES`; each process then uses logical GPU 0.
Run different output roots on different GPUs. Do not let two processes write the
same campaign/model directory.

## Data and saved checkpoints

Recipes download base models and WikiText-2/C4 through the Hugging Face cache.
Set `[model].cache_dir` to use another location, and authenticate for gated
models with `hf auth login`. To freeze the exact sampled tokens for repeated
comparisons, prepare them once:

```bash
scripts/prepare_data.sh --config configs/models/qwen3-8b-recalkv-budget.toml \
  --seed 1 --output artifacts/data/qwen3_8b_seed1 --include-ppl
export AFTERMATH_DATA_DIR="$PWD/artifacts/data/qwen3_8b_seed1"
export AFTERMATH_PPL_INPUTS="$AFTERMATH_DATA_DIR/ppl_inputs.pt"
```

Add `--download-model` to cache the base model too. The generated manifest records
token hashes; loaders verify the dataset, seed, length, revision, and checksums.
Unset these variables before switching to another data budget or model. Optional
`AFTERMATH_WIKITEXT_REVISION` and `AFTERMATH_C4_REVISION` pin dataset revisions.
Historical bit-identical replay requires the original token manifests.
C4 uses the fixed 256 document IDs and offsets shipped in `resources/c4_windows.json`.
If multiple cached C4 validation Arrow files exist, select one with
`AFTERMATH_C4_VALIDATION_ARROW`.

Evaluate an existing PALU/AfterMath checkpoint without training it again:

```bash
aftermath-evaluate \
  --model_path artifacts/aftermath-qwen3-8b-seed-1/palu/models/target_kv_ratio_0.7 \
  --model_type palu --tasks hellaswag,mmlu,piqa,wikitext2,c4 \
  --max_length 2048 --batch_size 1 --num_fewshot 0 --device 0 \
  --output_path artifacts/reevaluation/qwen3_8b
```

For individual pipeline stages, use `aftermath-kv fit`, `select`, `build`, or
`evaluate` with `--config`. Use `--help` on any command to inspect its options.

## Short benchmarks

```bash
scripts/paper/short.sh 0 qwen3_8b --dry-run
scripts/paper/short.sh 0 qwen3_8b --methods baseline palu recalkv aftermath
scripts/paper/short.sh 1 llama3_8b --methods baseline palu recalkv aftermath
# Other profile keys: llama2_7b, qwen3_14b, qwen3_32b, phi4_14b
```

Profiles freeze the seed-1 extended-budget recipe. Check `configs/paper/short/`
for each retained ratio and model-specific learning rate. Resume with the same
command. Keep both `experiments/` and `jobs/`; reports alone cannot recreate a
trained checkpoint. Training is expensive; the dry run performs no downloads,
does not inspect a GPU, and writes nothing.

The final Eigen curves may use the separate error-threshold protocol, rather
than the short runner's optional matched-ratio `--methods eigen`:

```bash
python -m aftermath_kv.campaign.eigen_epsilon --help
python -m aftermath_kv.campaign.eigen_epsilon_calibrate --help
```

Use the saved calibration bundle to preserve full-precision selected thresholds.
Do not label a failed budget search as a uniform-rank result. Old BF16 numerical
recovery cohorts are intentionally not mixed into new FP16 runs.

## MLP+QR, DirectQR, MatryoshkaKV and earlier controls

These remain available through the generic method adapters and archived experiment
configs, even when not selected in the final paper plots:

```bash
scripts/paper/campaign.sh 0 overview configs/campaigns/method_overview_qwen3_8b.toml --dry-run
scripts/paper/campaign.sh 0 matched configs/campaigns/recalkv_budget_qwen3_8b_matryoshka_kv.toml \
  --matched-partition matryoshka_kv --dry-run
scripts/paper/campaign.sh 0 compare configs/campaigns/direct_qr_palu_b200.toml --dry-run
```

Remove `--dry-run` to execute. The historical `b200` filename denotes the archived
recipe, not a hardware check. Respect the distinct data/step/seed budgets in each
config instead of pooling all these runs into the seed-1 paper cohort.

## LongBench (21 tasks, middle truncation)

Use `scripts/paper/campaign.sh GPU longbench CONFIG [--dry-run]` with these exact
profiles. The selected configs use a 32K maximum input, greedy generation,
task-specific generation limits and chat formatting; Qwen thinking is disabled.
This is PALU-style truncation, not lm-eval's generic right-truncation path.

| Model / protocol | Profiles under `configs/campaigns/` |
|---|---|
| Qwen3-8B, 2K update, 0.7 | `longbench_qwen3_8b_ratio_0_7_matched_256_palu_pair.toml`, `longbench_qwen3_8b_ratio_0_7_matched_256_recalkv.toml` |
| Qwen3-8B, 0.6 / 0.8 | `longbench_qwen3_8b_ratio_0_6_palu_pair_2k.toml`, `longbench_qwen3_8b_ratio_0_6_recalkv_2k.toml` and corresponding `0_8` files |
| Qwen3-32B, matched 8K update | `longbench_qwen3_32b_ratio_0_6_matched_8k.toml`, corresponding `0_7` and `0_8` files |
| Phi-4, corrected cached RoPE | `longbench_phi4_14b_ratio_0_7_fixed_rope_gpu0.toml`, `longbench_phi4_14b_ratio_0_7_fixed_rope_gpu1.toml`; corresponding `0_6` / `0_8` files |

```bash
scripts/paper/campaign.sh 0 longbench configs/campaigns/longbench_phi4_14b_ratio_0_7_fixed_rope_gpu0.toml
scripts/paper/campaign.sh 1 longbench configs/campaigns/longbench_phi4_14b_ratio_0_7_fixed_rope_gpu1.toml
```

Phi's `gpu0` profile includes baseline+PALU and `gpu1` includes ReCalKV+AfterMath.
The 0.6/0.8 profiles reuse the baseline conceptually and do not rerun it.
Qwen matched compressed-only profiles likewise require a separate baseline;
baseline-only configs are in `configs/paper/longbench/`. Run each once per model.
For example: `scripts/paper/campaign.sh 0 longbench paper/longbench/qwen3_8b_baseline.toml`.
Keep baseline and compressed reports explicitly paired; no automatic archive
selection occurs. The existing campaign retains the configured model artifacts,
continues independent methods after a failure, and records incomplete coverage.

## RULER pilot

```bash
scripts/paper/campaign.sh 0 ruler configs/campaigns/ruler_qwen3_8b_pilot.toml --dry-run
scripts/paper/campaign.sh 1 ruler configs/campaigns/ruler_qwen3_32b_pilot.toml --dry-run
```

This is 13 tasks × 10 examples × 4 lengths (4K–32K), not a full-size RULER run.
Data generation fetches the pinned NVIDIA source and necessary assets at runtime.
They are not vendored in Git. Record the generated data hashes and preparation log.

## Quantization and token eviction

```bash
scripts/paper/cache_composition.sh 0 aftermath --dry-run
scripts/paper/cache_composition.sh 1 recalkv --dry-run
```

Remove `--dry-run` for the Qwen3-8B study: retained ratios 0.5/0.6/0.7,
unquantized/4-bit/3-bit controls, and the configured five-task eviction study.
The config fixes calibration/update budgets and upstream revisions. Record
achieved cache ratios and actual byte accounting, not just requested ranks.
Quantization quality simulation is not evidence of faster decode. The combined
two-tier experiment remains exploratory and is not silently included in the paper.

## Layer preservation and objective ablation

```bash
scripts/paper/layer_preservation.sh \
  --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --palu PATH_TO_PARENT --ours PATH_TO_REFINED --output artifacts/preservation/qwen3_8b \
  --nsamples 64 --seqlen 2048 --seed 2 --dtype float16
```

These use every held-out validation sequence at every layer, always with native
prefix activations. End-to-end perplexity instead propagates compressed outputs.
The fresh attention-target versus decoder-target paired experiment takes a
read-only archived summary and checks its parent checkpoint/data hashes:

```bash
scripts/paper/decoder_objective.sh prepare --root artifacts/objective-v1 --summary ARCHIVED_SUMMARY.json
CUDA_VISIBLE_DEVICES=0 scripts/paper/decoder_objective.sh worker --root artifacts/objective-v1 --arm attention
CUDA_VISIBLE_DEVICES=1 scripts/paper/decoder_objective.sh worker --root artifacts/objective-v1 --arm decoder
scripts/paper/decoder_objective.sh summarize --root artifacts/objective-v1
```

Run workers concurrently in separate terminals. It saves candidate and selected
states, records the common decoder gate, and never edits the archived handoff.
No outcome of this experiment is assumed in the release.

## Decode microbenchmark

```bash
scripts/paper/decode_latency.sh \
  --models artifacts/paper/short/llama2_7b/experiments/llama2_7b-seed_1-palu_plus_plus/palu/models \
  --output artifacts/latency/llama2
```

This requires CUDA/Triton and real retained factors. It uses 3 rounds, 25 warmups,
100 timed calls and 4K/16K/64K prefixes (override with `--lengths`). It fetches attributed, pinned upstream
kernel code, applies checked tail masks, and compares growing/fixed cache controls.
Report its scope as attention-module timing, not complete-model throughput.
Prefixes beyond Llama2's native 4K window are operator-shape measurements, not
long-context quality validation. `--campaign` remains an explicit legacy-layout
input; new runs should pass the retained model directory with `--models`.

## Export tables and figures

```bash
python -m aftermath_kv.reporting.paper short \
  --root artifacts/paper/short/qwen3_8b --output artifacts/figures/qwen3_8b
python -m aftermath_kv.reporting.paper longbench \
  --root PATH_TO_COMPRESSED_CAMPAIGN --root PATH_TO_BASELINE_CAMPAIGN \
  --model Qwen3-8B --output artifacts/figures/longbench
python -m aftermath_kv.reporting.plot_ruler --input SUMMARY.csv --output artifacts/ruler.pdf
python -m aftermath_kv.reporting.plot_cache_composition --help
python -m aftermath_kv.reporting.plot_palu_llama2_latency --help
```

The report exporter writes CSV, LaTeX and plots from explicit result roots. It
rejects duplicates/non-finite scores, records input hashes and labels partial
coverage rather than inventing missing rows. There are no scores bundled with
the source release. Recipes are named by experiment rather than final paper
table numbers. Checkpoint and result archive URLs can be added when available.
