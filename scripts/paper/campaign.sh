#!/usr/bin/env bash
# Usage: campaign.sh GPU {longbench|ruler|matched|overview|sota|compare} CONFIG [flags]
source "$(dirname -- "$0")/../_python.sh"
gpu="${1:?GPU required}"; action="${2:?campaign action required}"; config="${3:?config required}"; shift 3
export CUDA_VISIBLE_DEVICES="$gpu"
exec "$aftermath_python" -m aftermath_kv.cli campaign "$action" --config "$config" "$@"
