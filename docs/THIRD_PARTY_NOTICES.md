# Third-party research references

The independent PALU inference kernels implement the grouped latent-cache
algebra described by PALU (MIT-licensed reference:
<https://github.com/shadowpa0327/Palu>). They are not a copy of its legacy
Llama-specific kernel. The inference plugin subclasses vLLM's Apache-2.0
model/runtime interfaces, pinned at v0.30.0:
<https://github.com/vllm-project/vllm/tree/v0.30.0>.

The native ReCalKV implementation is adapted from the algorithms in
"ReCalKV: Low-Rank KV Cache Compression via Head Reordering and Offline
Calibration" and its Apache-2.0 reference implementation:
<https://github.com/XIANGLONGYAN/ReCalKV> (audited at commit
`ea548d5c5d7a7240d75a0c91daa40c335ced5a82`). No third-party model weights are
redistributed by this project.

The matched-budget MatryoshkaKV implementation is an independent
reimplementation of the algorithms described in "MatryoshkaKV: Adaptive KV
Compression via Trainable Orthogonal Projection" (arXiv:2410.14731). Its
public research repository did not declare a top-level software license when
audited, so source code from that repository is not copied here.

## Additional components and release review

- Model adapters in `src/aftermath_kv/models/` import and, where indicated by
  retained file headers, adapt Hugging Face Transformers implementations. Preserve
  their Apache-2.0 notices. The root lock pins Transformers; weights/tokenizers
  have their own upstream terms and are never included in the source release.
- The RULER integration downloads NVIDIA's pinned generator and assets into the
  user artifact directory. Its revision and required notices are recorded in
  `RULER_NOTICE.md` and `evaluation/ruler.py`; it is not vendored as project code.
- LongBench tasks/scoring come through the pinned `lm-eval[longbench]` dependency.
  Dataset licensing/access conditions remain with each upstream dataset.
- The attention-module latency benchmark fetches pinned PALU/ReCalKV reference
  kernel source at runtime and applies checked masking adjustments. Those fetched
  kernels are distinct from the independently implemented vLLM paths described
  above. Preserve their downloaded license headers and recorded source hashes.

The root MIT license applies to the original project code. Third-party components
retain their own licenses and notices; the root license does not relicense them.
Review third-party obligations before public distribution and preserve the
upstream notices described above.
