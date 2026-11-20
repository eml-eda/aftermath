# AfterMath documentation

Start with the [project README](../README.md) for installation, a CPU smoke test,
and a Qwen3-8B compression example.

| Guide | Purpose |
|---|---|
| [Reproduction commands](REPRODUCE.md) | Short benchmarks, LongBench, RULER, quantization, eviction, local preservation, and decode timing |
| [Protocols](PROTOCOLS.md) | Data splits, training budgets, cache accounting, and comparison boundaries |
| [Verification](VERIFICATION.md) | Executed checks, environment, and limits of CPU validation |
| [Contributing](../.github/CONTRIBUTING.md) | Development setup and test conventions |
| [Third-party notices](THIRD_PARTY_NOTICES.md) | Baseline attribution and upstream licenses |
| [RULER notice](RULER_NOTICE.md) | Upstream benchmark notice |
| [BibTeX citation](CITATION.bib) | Current paper citation |
| [Optional vLLM runtime](../inference/vllm_palu/README.md) | Separate inference environment and benchmark commands |

Maintainer references: [source migration](MIGRATION.md),
[detailed file inventory](source_migration.json), and [release procedure](RELEASE.md).
These record the transition from the research repository; users can run the
public package without the old checkout or its Git history.

Compressed checkpoints and token archives are currently regenerated using the
supplied recipes. Generated results and paper figures are not stored in Git.
