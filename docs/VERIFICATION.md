# Release verification — 2026-11-19

Scope: source migration, packaging, CPU numerical regressions and launch/config
validation. These checks do **not** rerun the full paper or certify target-GPU
latency, memory consumption or scores.

## Initial source-refactor checks

| Check | Result |
|---|---|
| Complete CPU suite, including optional inference CPU helpers | **495 passed**, 202 GPU/integration cases deselected |
| Ruff (`src`, `tests`, source-export script) | Passed |
| Python syntax (`src`, optional inference, tests, scripts) | Passed |
| Shell launcher syntax | Passed |
| Lock consistency (`uv lock --offline --check`) | Passed |
| Source distribution and wheel (`uv build --offline`) | Passed |
| Wheel imported from a temporary installation, outside checkout | 148 submodules imported without error |
| Bundled configs | 11 experiment + 63 campaign configs and 6 short profiles parsed |
| CLI dry runs | Generic pipeline, short recipes, overview, matched budget, DirectQR comparison, RULER and baseline-only LongBench passed |
| Fresh-process launchers | Data preparation/short/cache dry runs and preservation/objective/latency/evaluation help passed |
| Tracked-source audit | No checkpoint/dataset/log/archive files or obvious credential literals detected |
| Wheel artifact audit | No checkpoints, datasets, logs or generated figures |

The CPU smoke performs a tiny Qwen PALU forward/backward/update and compares
cached decode with a full forward pass. The observed maximum absolute cached
decode error was `5.59e-8` in FP32. Fresh-process tests cover the import-order
cycle found and fixed during installed-wheel validation.

Other regressions cover factor gradients/folding, Qwen head dimensions, Phi
SDPA and absolute cached RoPE, serialization, evaluation finite checks, data
checksums, reporting completeness, resume invalidation and optional paged-cache
CPU oracles. Mock preflight tests explicitly exercise release branches and
no-Git installations; they do not claim that CUDA ran.

## Environment and limits

Python 3.12.3; PyTorch 2.7.1+cu128 (CUDA hidden for tests); Transformers 5.3.0;
datasets 3.6.0; Accelerate 1.10.1; lm-eval 0.4.12; pytest 8.4.1; uv 0.6.5.
Tests reused already installed dependencies without syncing the research
environment. The wheel itself was installed into a new temporary target and
tested from `/tmp`; a fresh network installation of every dependency was **not**
performed. The lock resolved offline. The optional full vLLM engine and the
cu130 environment were not installed or exercised in this verification.

There were 18 dependency/runtime warnings (including deprecations); warnings
are not evidence of failing numerical assertions. Full GPU/integration tests
remain an explicit separate tier. No models or datasets were downloaded and
no research workstation jobs were stopped or launched by the release checks.

## AfterMath rename verification

The subsequent naming-only release migration was checked again:

- **516 CPU tests passed**, 202 GPU/integration cases deselected. This includes
  legacy/new import identity, old pickle class paths, console aliases,
  environment-variable precedence, unmodified training recipes, and AfterMath
  display labels without changing serialized result identifiers.
- All **151 canonical package submodules** and their `stief_attention` aliases
  imported as identical module objects from a temporary wheel installation
  outside the checkout. Both namespaces share one method registry.
- The installed-wheel CPU smoke passed with cached-decode error `5.59e-8`.
- Public short-recipe and cache-composition launchers accepted `aftermath` in
  dry-run mode. The named Qwen3-8B example matches the paper recipe at ratio 0.7.
- Ruff, Python/shell syntax, offline lock validation, and wheel/sdist builds
  passed. All **154 external dependency versions and sources are unchanged**.

The method name is **AfterMath**, the distribution/primary CLI is `aftermath-kv`,
and the canonical import namespace is `aftermath_kv`. The package-name change
does not alter algorithms, checkpoints, calibration data, optimizer settings,
or experimental claims. Full GPU campaigns were not rerun. Dependencies in the
research environment were not installed, upgraded or resynced.

## Repeat

After installing the release environment, run `scripts/check_release.sh`.
For optional inference CPU coverage:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH="$PWD/inference/vllm_palu/src" \
  uv run --no-sync pytest
```

Before publication, complete the human approvals in [RELEASE.md](RELEASE.md).
Source-only export is separate from pushing this research repository's history.
