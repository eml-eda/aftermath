# Third-party notices

Original AfterMath code is MIT-licensed. Adapted code retains its upstream license.

- [Transformers](https://github.com/huggingface/transformers) (Apache-2.0):
  model adapters; copyright and modification notices are in the source headers.
- [ReCalKV](https://github.com/XIANGLONGYAN/ReCalKV/tree/ea548d5c6c648316f009770a2e54b80fa16c6b06)
  (Apache-2.0): head reordering, offline calibration, and quantization adaptations.
  Timing benchmarks download its pinned reference kernels and license at runtime.
- [PALU](https://github.com/shadowpa0327/Palu) (MIT): grouped low-rank method reference.
  Our optional inference kernels are independently implemented.
- [MatryoshkaKV](https://github.com/The-kamisato-Sii/MatryoshkaKV-cache):
  independent implementation of the paper's algorithm; no upstream source is copied.
- [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0): optional inference dependency.
- [RULER](RULER_NOTICE.md) is downloaded at runtime; LongBench uses `lm-eval`.

The [Apache-2.0 license](licenses/Apache-2.0.txt) is included here.
Model weights and datasets are not bundled and retain their own terms.
