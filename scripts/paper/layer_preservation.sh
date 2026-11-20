#!/usr/bin/env bash
# Supply --model --revision --palu --ours --output (and optionally --recalkv).
source "$(dirname -- "$0")/../_python.sh"
exec "$aftermath_python" -m aftermath_kv.evaluation.layer_preservation "$@"
