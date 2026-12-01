# Development

Use Python 3.12 and the locked environment. For CPU work:

```bash
uv sync --locked --extra cpu --extra all
source .venv/bin/activate
python -m aftermath_kv.smoke
ruff check src tests
pytest
```

The smoke test runs a tiny random Qwen model through a forward/backward update
and compares cached decode against a full forward pass. It needs no model or
dataset downloads. `scripts/check_release.sh` runs these same fast checks plus a
paper-recipe dry run. Real-model and GPU tests are opt-in:

```bash
pytest -m "gpu or integration"
```

## Code layout

All core code is in `src/aftermath_kv/`:

| Module | Purpose |
|---|---|
| `decomposition/`, `training/` | Low-rank factors and reconstruction objectives |
| `models/`, `runtime/` | Attention implementations and checkpoint loading |
| `data/`, `evaluation/` | Calibration data and benchmark evaluation |
| `methods/`, `commands/` | Method adapters and stage entry points |
| `campaign/`, `reproduce.py` | Resumable experiment runners |
| `reporting/`, `cache/` | Numerical summaries/tables and quantization/eviction |
| `research/`, `benchmarks/` | Diagnostic tools and controlled ablations |

For the main method, start with `training/palu.py` and
`commands/palu_pipeline.py`. `methods/palu.py` connects these to the CLI.

## Checkpoints

The package is `aftermath_kv`; commands use the `aftermath-*` prefix and
environment options use `AFTERMATH_*`. The method/result identifier is
`aftermath`. MLP+QR and DirectQR controls use the `learned_qr` adapter.

Keep generated data and checkpoints under `artifacts/`. Do not edit provenance
records or reuse an output directory after changing its recipe or source.
The short runner verifies saved outputs before resuming; changed inputs require
a new output root. The generic `aftermath-kv run` command executes its stages
directly; use the paper runner when validated resume is needed.

## Validation scope

Release checks cover CPU tests, installed-wheel imports and commands, and
the numerical smoke test. CUDA memory, throughput, and full paper campaigns
require validation on the target hardware. The optional vLLM runtime is tested
and installed separately; see [its guide](../inference/vllm_palu/README.md).

See [contributing](../.github/CONTRIBUTING.md) for submission conventions.
