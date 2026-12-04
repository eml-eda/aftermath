# Development

Use Python 3.12 and the locked environment. For CPU work:

```bash
uv sync --locked --extra cpu --extra all
source .venv/bin/activate
ruff check src tests
pytest
```

Real-model and GPU tests are opt-in:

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

Unit tests do not validate target-GPU memory, throughput, or full paper campaigns.
Those require validation on the target hardware. The optional vLLM runtime is tested
and installed separately; see [its guide](../inference/vllm_palu/README.md).

See [contributing](../.github/CONTRIBUTING.md) for submission conventions.
