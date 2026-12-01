#!/usr/bin/env bash
# Usage: decoder_objective.sh {prepare|worker|summarize|controls} --root NEW_DIR [flags]
source "$(dirname -- "$0")/../_python.sh"
exec "$aftermath_python" -m aftermath_kv.research.decoder_objective_ablation "$@"
