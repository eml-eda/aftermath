# Experiment configs

Start with [`aftermath-qwen3-8b.toml`](aftermath-qwen3-8b.toml): Qwen3-8B,
retained KV ratio 0.7, with decoder-output refinement and short-task evaluation.

| Directory | Use |
|---|---|
| [`paper/short/`](paper/short/) | Frozen seed-1 recipes for six models; run with `scripts/paper/short.sh GPU MODEL` |
| [`paper/longbench/`](paper/longbench/) | Baseline-only LongBench recipes |
| [`models/`](models/) | Base model/data settings shared by experiment recipes |
| [`campaigns/`](campaigns/) | LongBench/RULER, baseline comparisons, quantization/eviction, and research ablations |
| [`inference/`](inference/) | Optional vLLM benchmark configurations |

Use [the reproduction guide](../docs/REPRODUCE.md) to choose the correct campaign
and launcher. Campaign files are multi-experiment recipes and are run through
`aftermath-kv campaign`; standalone model configs use `aftermath-kv run`.
Model settings alone do not enable AfterMath: the PALU adapter must have
`decoder_finetune = true`, as in the quickstart and paper recipes.

Ratios are fractions **retained**, not removed. For example, `0.7` retains 70%
of the original KV-cache activation elements. Initialization and refinement
data have separate sections; preserve both when comparing methods.
