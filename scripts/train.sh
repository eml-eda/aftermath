#!/usr/bin/env bash
# Example: scripts/train.sh --config configs/qwen3-8b.toml --dry-run
source "$(dirname -- "$0")/_python.sh"
exec "$aftermath_python" -m aftermath_kv.cli run "$@"
