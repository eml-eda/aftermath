#!/usr/bin/env bash
# List protocols: scripts/reproduce_paper.sh list
# One model: scripts/reproduce_paper.sh short --profile paper/short/qwen3_8b.toml --dry-run
source "$(dirname -- "$0")/_python.sh"
exec "$aftermath_python" -m aftermath_kv.reproduce "$@"
