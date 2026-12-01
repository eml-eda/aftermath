#!/usr/bin/env bash
# Figure 7. Supply trained-allocation timing JSONs with --profile-sources.
source "$(dirname -- "$0")/../_python.sh"
gpu="${1:?GPU required}"; shift
export CUDA_VISIBLE_DEVICES="$gpu"
exec "$aftermath_python" -m aftermath_kv.benchmarks.benchmark_shape_latency \
  --paper-shapes --policies growing --output artifacts/paper/shape-latency "$@"
