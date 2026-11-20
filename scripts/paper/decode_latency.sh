#!/usr/bin/env bash
# GPU benchmark. Requires real retained Llama-2 AfterMath checkpoints, not random factors.
source "$(dirname -- "$0")/../_python.sh"
exec "$aftermath_python" -m aftermath_kv.benchmarks.benchmark_palu_llama2_latency \
  --lengths 4096 16384 65536 --rounds 3 --warmups 25 --repeats 100 "$@"
