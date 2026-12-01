#!/usr/bin/env bash
# Usage: short.sh GPU MODEL [--methods baseline palu recalkv aftermath eigen] [--dry-run]
source "$(dirname -- "$0")/../_python.sh"
gpu="${1:?GPU required}"; model="${2:?model key required, e.g. qwen3_8b}"; shift 2
export CUDA_VISIBLE_DEVICES="$gpu"
exec "$aftermath_python" -m aftermath_kv.reproduce short \
  --profile "paper/short/$model.toml" --output "artifacts/paper/short/$model" "$@"
