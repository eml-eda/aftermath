# Contributing

Use Python 3.12 and one explicit CPU/CUDA extra from the lockfile. Do not sync
the independently locked `inference/vllm_palu` environment into the training
environment. See the README for installation.

Public code lives under `src/aftermath_kv/`. Keep method-specific CLI adapters
in `methods/`, factorization in `decomposition/`, architectures in `models/`,
objectives in `training/`, data in `data/`, and metrics in `evaluation/`.
Use package imports and `python -m ...`; do not mutate `sys.path`.

Add CPU tests for numerical changes, serialization compatibility and CLI/config
changes. Model downloads and real GPU tests require the `integration` / `gpu`
markers and must be run explicitly. Run `ruff check src tests` and `pytest` before a PR.

Never commit datasets, token tensors, checkpoint weights, logs, generated plots
or private paths/credentials. Put all generated work under `artifacts/`.
Do not hand-edit `artifact.json`/`run.json` or reuse a result directory after
changing its protocol. Report achieved ratios, dtype and incomplete coverage.

See [development](../docs/DEVELOPMENT.md) for the code layout and validation scope.

Keep commits focused and explain numerical/protocol changes in the PR. Do not
claim passing CPU unit tests reproduces a GPU paper result. Publication,
licensing, history cleanup and remote pushes require maintainer review.
