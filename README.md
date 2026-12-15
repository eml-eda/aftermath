# AfterMath

*Mind what comes after attention.*

Official implementation of [**AfterMath: KV Cache Compression Is More Than
Attention Reconstruction**](https://arxiv.org/abs/2601.21686).

**AfterMath compresses the KV cache by learning low-rank factors that preserve
the complete decoder-block output.** Starting from PALU factors at fixed ranks,
it refines the compressed attention parameters while keeping the rest of the
model frozen. The objective accounts for attention, residual connections, and
the MLP.

Each block's update is retained only if it reduces decoder-output reconstruction
error on the full refinement set; benchmark labels are never used for selection.

[Paper](https://arxiv.org/abs/2601.21686) · [Reproduce experiments](docs/REPRODUCE.md) ·
[Protocols](docs/PROTOCOLS.md) · [MIT license](LICENSE)

![AfterMath method overview: a frozen teacher and compressed decoder block share inputs; the loss at the complete block output trains only the highlighted attention parameters.](docs/assets/method.png)

*Method overview from the paper. Query projections, normalization, and the MLP
stay frozen; the highlighted low-rank factors and fused output projection are
refined using the complete decoder-block output.*

Highlights from the paper:

- At 50% retained cache, Qwen3-14B WikiText-2 perplexity falls from **21.90
  (PALU) to 10.16 (AfterMath)**.
- On 32K-token RULER, Qwen3-32B at 70% retained cache scores **89.82**, compared
  with **89.85** for the full-cache model.

## Install

Requires **Python 3.12**, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU for
model compression and evaluation.

```bash
git clone https://github.com/eml-eda/aftermath.git
cd aftermath
uv sync --locked --extra cu128 --extra all
source .venv/bin/activate
```

Choose one PyTorch extra: `cu128` for CUDA 12.8, `cu130` for CUDA 13.0/Blackwell,
or `cpu` for tests. Use a separate environment when switching stacks. The optional
[vLLM runtime](inference/vllm_palu/README.md) has its own environment.

## Compress a model

The example compresses **Qwen3-8B to 70% of its original KV cache** and evaluates
HellaSwag, MMLU, PIQA, WikiText-2, and C4.

```bash
# Preview the stages without downloading models or running training.
aftermath-kv run --config configs/aftermath-qwen3-8b.toml --dry-run

# Calibrate, allocate ranks, refine, and evaluate on GPU 0.
CUDA_VISIBLE_DEVICES=0 aftermath-kv run --config configs/aftermath-qwen3-8b.toml
```

Edit `target_kv_ratios` in the [config](configs/aftermath-qwen3-8b.toml) to change
the retained cache fraction: `0.7` means **70% retained**, not 70% removed.
AfterMath uses the `palu` adapter with `decoder_finetune = true`.

Outputs are saved under `artifacts/aftermath-qwen3-8b-seed-1/palu/`:

- `state/`: calibration statistics and selected ranks.
- `models/target_kv_ratio_0.7/`: compressed checkpoint.
- `results/target_kv_ratio_0.7/`: evaluation results.

Base models and WikiText-2/C4 are downloaded through Hugging Face. For gated
models, accept their license and run `hf auth login`. Compressed checkpoints
are currently generated locally; no pretrained compressed weights are hosted.

## Reproduce paper experiments

```bash
# AfterMath and matched-budget baselines; rerun the same command to resume.
scripts/paper/short.sh 0 qwen3_8b

# Export numerical results and tables. Figure-generation code is not bundled.
python -m aftermath_kv.reporting.paper short \
  --root artifacts/paper/short/qwen3_8b --output artifacts/tables/qwen3_8b
```

Main profiles cover **Qwen3-8B/14B/32B, Llama3-8B, and Phi-4-14B**.
The default comparison includes baseline, PALU, ReCalKV, Eigen, and AfterMath.
MatryoshkaKV and MLP+QR/DirectQR remain separate research controls.
The [reproduction guide](docs/REPRODUCE.md) provides commands for each experiment,
including LongBench, RULER, quantization, objective ablations, and decode timing.
See [configs](configs/README.md) for the available recipes and
[protocols](docs/PROTOCOLS.md) for data and training settings.

## Repository

| Directory | Contents |
|---|---|
| [`src/aftermath_kv/`](src/aftermath_kv/) | Compression, model adapters, training, and evaluation |
| [`configs/`](configs/) | Quickstart, model settings, and experiment recipes |
| [`scripts/paper/`](scripts/paper/) | Reproduction launchers |
| [`tests/`](tests/) | CPU and optional GPU tests |
| [`docs/`](docs/) | Reproduction, protocols, development, and third-party notices |
| [`inference/`](inference/) | Optional vLLM runtime |

For development and unit-test instructions, see [development](docs/DEVELOPMENT.md).

## Citation

If you use AfterMath, please cite the paper ([BibTeX](docs/CITATION.bib)):

```bibtex
@misc{benfenati2026aftermathkvcachecompression,
  title={AfterMath: KV Cache Compression Is More Than Attention Reconstruction},
  author={Luca Benfenati and Matteo Risso and Michele Magno and Andrea Vannozzi and Ahmet Caner Yüzügüler and Lukas Cavigelli and Daniele Jahier Pagliari and Alessio Burrello},
  year={2026},
  eprint={2601.21686},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2601.21686},
}
```

Original project code is released under [MIT](LICENSE). See
[third-party notices](docs/THIRD_PARTY_NOTICES.md) for baseline attribution and
upstream licenses.
