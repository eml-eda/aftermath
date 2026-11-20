# AfterMath

*Mind what comes after attention.*

**AfterMath** learns low-rank KV-cache factors by reconstructing the complete
decoder-layer output, including the computations after attention. This is the
method previously called **PALU++ / BeyondAttention**, with matched-budget
baselines included. The package is `aftermath_kv`, installed as `aftermath-kv`.
Released under the [MIT license](LICENSE). The current citation is the original
StiefAttention preprint; an AfterMath-specific citation will follow. Checkpoint
downloads are not currently hosted; see [CITATION.bib](docs/CITATION.bib) and the
[release checklist](docs/RELEASE.md).

The core idea is to initialize grouped low-rank K/V factors with PALU, then optimize
the **complete decoder-layer output** while keeping the base model frozen.
Queries, normalization and MLP parameters remain frozen; gradients still pass
through the frozen downstream computations. A decoder-output acceptance gate
restores a layer's initialization when the final candidate is worse.

Architecture overview: frozen model → activation/covariance calibration → grouped
K/V factors → optional decoder-output refinement → compressed-cache inference.
An architecture figure can be added with the final paper; no generated results,
figures, datasets or model weights are required in this repository.

## Supported methods and models

| Method | Entry/config choice |
|---|---|
| Native baseline | `baseline` |
| PALU, grouped G-LRD | `palu`, decoder refinement disabled |
| AfterMath | `palu`, `decoder_finetune = true` |
| ReCalKV | `recalkv` |
| MatryoshkaKV adaptation | `matryoshka_kv` |
| EigenAttention | `eigen`; keep fixed-error and matched-ratio protocols separate |
| Original MLP+QR / DirectQR | `stief`, `parameterization = "mlp_qr"` / `"direct_qr"` |

Model families: Llama, Qwen3 and Phi-3 architecture (including
`microsoft/phi-4`, the 14B model). Paper profiles pin revisions for Qwen3-8B/14B/32B,
Llama-2-7B, Llama3-8B and Phi-4. MatryoshkaKV and ReCalKV are native adaptations;
a matched-data-budget comparison is **not** a reproduction of every setting in
their original papers. [Protocols and limitations](docs/PROTOCOLS.md) explain the distinctions.

## Installation

Python **3.12** is required. Keep the inference/vLLM environment separate.

```bash
git clone https://github.com/eml-eda/aftermath.git
cd aftermath

# CPU tests, development and plotting; no model download required.
uv sync --locked --extra cpu --extra all
uv run --no-sync python -m aftermath_kv.smoke
uv run --no-sync pytest

# Instead of cpu, choose exactly ONE GPU extra in a separate environment:
uv sync --locked --extra cu128 --extra all
# or, for the repository's CUDA-13/Blackwell environment:
uv sync --locked --extra cu130 --extra all
```

The lock pins PyTorch 2.7.1 for CPU/cu128 and 2.12.1 for cu130, Transformers 5.3.0
and lm-eval 0.4.12. Your NVIDIA driver must support the chosen wheel runtime;
`nvidia-smi`'s CUDA label alone does not identify the Python environment.
Do not sync another checkout's active training environment. After installation,
use `uv run --no-sync` or activate `.venv`; launchers never sync packages.

Optional dependencies are grouped under `eval`, `plots`, `ruler` and `all`.
The separately locked [vLLM plugin](inference/vllm_palu/README.md) is optional and
not necessary for compression, perplexity or LongBench.

## Quickstart

```bash
source .venv/bin/activate
aftermath-kv methods
aftermath-kv run --config configs/aftermath-qwen3-8b.toml --dry-run
python -m aftermath_kv.smoke
```

The smoke test constructs a tiny random Qwen model on CPU, updates only the PALU
parameters, and checks cached decode against a full forward pass. It does not
measure paper quality.

For an actual compression experiment, edit a TOML profile under `configs/` and run:

```bash
CUDA_VISIBLE_DEVICES=0 scripts/train.sh --config YOUR_CONFIG.toml
# Or run individual stages without rebuilding a retained checkpoint:
aftermath-kv fit --config YOUR_CONFIG.toml --method palu
aftermath-kv select --config YOUR_CONFIG.toml --method palu
aftermath-kv build --config YOUR_CONFIG.toml --method palu
aftermath-kv evaluate --config YOUR_CONFIG.toml --method palu
```

AfterMath uses the PALU adapter with `decoder_finetune = true`, not a separate
model architecture. The [AfterMath example](configs/aftermath-qwen3-8b.toml) uses
the validated Qwen3-8B seed-1 recipe at retained ratio 0.7. For matched baseline
comparisons and all paper ratios, use [the frozen short profiles](configs/paper/short).

## Data and checkpoints

Accept any gated model license and authenticate with `hf auth login` or the
`HF_TOKEN` environment variable. Never put a token in a config or commit it.
Defaults use the Hugging Face cache; set `[model].cache_dir` for another location.

Training/calibration downloads are cache-first. For exact replay, materialize
the sampled tokens once and retain the generated manifest with the experiment:

```bash
scripts/prepare_data.sh --config configs/qwen3-8b-recalkv-budget.toml \
  --seed 1 --output artifacts/data/qwen3_8b_seed1 --include-ppl
export AFTERMATH_DATA_DIR="$PWD/artifacts/data/qwen3_8b_seed1"
export AFTERMATH_PPL_INPUTS="$AFTERMATH_DATA_DIR/ppl_inputs.pt"
```

Add `--download-model` to cache the base weights too. Preparation writes
calibration/update tensors, fixed held-out PPL tensors and SHA-256 hashes.
The loader refuses incompatible token budgets/seeds/model revisions and never
resamples a corrupt frozen input. Unset these variables before a different
protocol (for example an 8K update experiment).

C4 uses the original 256 document IDs and token offsets, shipped as readable JSON.
If multiple legacy validation Arrow caches exist, set
`AFTERMATH_C4_VALIDATION_ARROW` explicitly; the loader refuses to choose one silently.
Optional `AFTERMATH_WIKITEXT_REVISION` and `AFTERMATH_C4_REVISION` pin Hub data revisions.
Historical dataset revisions were not uniformly recorded, so **bit-identical
historical replay requires the original token manifests**, not just a seed.

Pretrained compressed checkpoints and sampled-token archives are not currently
hosted. Regenerate them from the supplied profiles, or provide compatible retained
artifacts. Model weights, datasets, generated figures and result archives are not
bundled with this source repository.

## Reproduce the experiments

[Reproduction guide](docs/REPRODUCE.md) · [Protocol details](docs/PROTOCOLS.md) ·
[Verification and limits](docs/VERIFICATION.md) · [Documentation index](docs/README.md)

```bash
scripts/reproduce_paper.sh list
scripts/paper/short.sh 0 qwen3_8b --dry-run
scripts/paper/short.sh 0 qwen3_8b --methods baseline palu recalkv aftermath

# Independent GPU/model, independent output/state:
scripts/paper/short.sh 1 llama3_8b --methods baseline palu recalkv aftermath
```

The short runner records resolved configurations, commands, logs, source hashes,
stage status and artifact checksums under `artifacts/paper/short/MODEL/`. Rerun the
same command to resume validated stages; changed source/recipes require a new
`--output`. Failed methods block only dependent jobs. Models are retained for
later generation evaluation; storage requirements can be substantial.
Resume verifies checkpoint/covariance contents, so reading large artifacts can
take time even when no retraining is needed. Changed prepared data are rejected.

Exact commands for LongBench, RULER, quantization, eviction, baselines/ablations,
layer preservation and decode timing are in [docs/REPRODUCE.md](docs/REPRODUCE.md).
The protocol manifest is available through `aftermath-paper list`.
There is no hidden best-result selection and no claim that all archived
exploratory campaigns belong in the paper.

## Tables and figures

The common plotting style uses readable Matplotlib defaults, no external fonts
or TeX installation. Generate reports from **explicitly supplied inputs**:

```bash
python -m aftermath_kv.reporting.paper short \
  --root artifacts/paper/short/qwen3_8b --output artifacts/figures/qwen3_8b
python -m aftermath_kv.reporting.plot_method_overview \
  --input YOUR_METHOD_OVERVIEW.csv --output_dir artifacts/figures/overview
python -m aftermath_kv.reporting.plot_layer_preservation \
  --input YOUR_LAYER_RESULTS.json --output artifacts/figures/layers
```

Check each CLI's `--help`. Never mix model revisions, calibration cohorts,
precision-recovery results or incomplete task sets in a single aggregate.

## Layout and development

```text
src/aftermath_kv/
  methods/         adapters and method registry
  models/          Llama, Qwen3, Phi attention/cache implementations
  decomposition/   PALU, ReCalKV, Eigen and learned factor algebra
  data/            calibration/update and held-out evaluation inputs
  training/        decoder refinement, Stief training, losses
  evaluation/      PPL/lm-eval, LongBench, RULER, preservation diagnostics
  cache/           quantization and eviction composition
  campaign/        resumable orchestration and controlled comparisons
  reporting/       tables and common-style plots
  research/        retained diagnostics/ablations, not default paper recipes
  resources/       fixed sampling metadata and protocol manifest
configs/           pinned models, campaigns, paper recipes
scripts/           thin portable launchers
tests/             CPU regressions; GPU/download tests opt-in
inference/         optional, independently locked vLLM plugin
artifacts/         ignored generated outputs
```

```bash
uv run --no-sync ruff check src tests
uv run --no-sync pytest
uv build
# GPU/integration tests require explicitly prepared resources:
uv run --no-sync pytest -m "gpu or integration"
```

Legacy checkpoint metadata readers and numerical equivalence tests are retained.
Python imports now use `aftermath_kv.*`; old top-level
`models`, `decompose`, `eval` and `plots` packages are no longer installed.
The former `stief_attention.*` namespace and `stief-attention`, `stief-evaluate`,
and `stief-paper` commands remain compatibility aliases. `AFTERMATH_*` environment
options take precedence over their old `STIEF_*` equivalents. Existing artifact
keys such as `palu_plus_plus` are unchanged; plots display **AfterMath**.
The historical StiefAttention MLP+QR/DirectQR baselines are not renamed to AfterMath.
[Migration notes](docs/MIGRATION.md) record the compatibility boundaries.

## Citation and licensing

The original project code is available under [MIT](LICENSE). Third-party methods
and code retain their own licenses and are attributed in
[THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

For now, cite the original StiefAttention preprint using [CITATION.bib](docs/CITATION.bib)
or [CITATION.cff](CITATION.cff). This citation predates the AfterMath formulation
and will be updated by the maintainers.

```bibtex
@misc{benfenati2026dontstieflearningkv,
  title={Don't be so Stief! Learning KV Cache low-rank approximation over the Stiefel manifold},
  author={Luca Benfenati and Matteo Risso and Andrea Vannozzi and Ahmet Caner Yüzügüler and Lukas Cavigelli and Enrico Macii and Daniele Jahier Pagliari and Alessio Burrello},
  year={2026},
  eprint={2601.21686},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2601.21686},
}
```

Do not publish the research Git history; use the reviewed, history-free snapshot
procedure in [docs/RELEASE.md](docs/RELEASE.md).
