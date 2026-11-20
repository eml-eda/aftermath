#!/usr/bin/env bash
# Usage: cache_composition.sh GPU {aftermath|recalkv} [--dry-run]
# Legacy method spelling palu_plus_plus is still accepted.
source "$(dirname -- "$0")/../_python.sh"
gpu="${1:?GPU required}"; method="${2:?method required}"; shift 2
export CUDA_VISIBLE_DEVICES="$gpu"
exec "$aftermath_python" -m aftermath_kv.campaign.cache_composition \
  --config "$repo_dir/configs/campaigns/qwen3_8b_cache_composition.toml" --method "$method" "$@"
