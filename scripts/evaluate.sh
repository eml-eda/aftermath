#!/usr/bin/env bash
# Forward the evaluator's flags; use --help for model paths, tasks and precision.
source "$(dirname -- "$0")/_python.sh"
exec "$aftermath_python" -m aftermath_kv.evaluation.evaluate "$@"
