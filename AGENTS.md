# Repository Guidelines

## Project Structure & Module Organization

The installed package is `src/aftermath_kv/`. Keep configuration, method registration and orchestration at its root; numerical algorithms in `decomposition/`; model implementations in `models/`; objectives in `training/`; dataset loaders in `data/`; metrics in `evaluation/`; plots in `reporting/`; and cache quantization/eviction in `cache/`. Experiment TOMLs live in `configs/`, portable launchers in `scripts/`, and CPU tests in `tests/`. Generated checkpoints and results belong under `artifacts/`, never in Git. The optional vLLM package has a separate environment under `inference/vllm_palu/`.

## Build, Test, and Development Commands

Use the locked Python 3.12 environment:

```bash
uv sync --locked --extra cpu --extra all
uv run --no-sync aftermath-kv run --config configs/qwen3-8b.toml --dry-run
uv run --no-sync pytest
uv run --no-sync ruff check src tests
```

Use one GPU extra instead of `cpu`: `cu128` for the archived CUDA 12.8 stack or `cu130` for the CUDA 13.0 stack. Do not sync multiple Torch extras or mutate an existing research environment. Run a full experiment with `uv run --no-sync aftermath-kv run --config <file>`.

## Coding Style & Naming Conventions

Use four-space indentation, type hints for public APIs, and Ruff-compatible imports. Modules, functions, variables, method IDs, and TOML keys use `snake_case`; classes use `PascalCase`; constants use `UPPER_SNAKE_CASE`. Keep orchestration generic and isolate method-specific logic in `src/aftermath_kv/methods/<method>.py`. Avoid `sys.path` mutation and hard-coded cache, device, or output paths. Use `python -m` entrypoints that also work from installed wheels.

## Testing Guidelines

Pytest discovers `tests/test_*.py`. Add fast CPU tests for configuration, registry capabilities, artifact compatibility, and CLI dry runs. Mark model-download or GPU tests with `integration` or `gpu`. Preserve legacy artifact-reader tests when changing serialization.

## Commit & Pull Request Guidelines

History uses short, imperative commit subjects; keep each commit focused, for example `Add EigenAttention method adapter`. Pull requests should explain behavior and configuration changes, list verification commands, and link relevant issues. Include plots or result excerpts when numerical outputs change. Do not commit model weights, caches, logs, or generated artifacts.

## Reproducibility & Security

Pin model revisions and dependencies for reported experiments. Never commit Hugging Face tokens or credentials. Prefer cache-first execution; use `offline = true` only after required assets are present. Treat `run.json` and `artifact.json` as provenance records and do not edit them manually.
