#!/usr/bin/env bash
# Usage: prepare_data.sh --config CONFIG --output artifacts/data/MODEL --include-ppl
# Add --download-model only when you also want to cache the base model weights.
source "$(dirname -- "$0")/_python.sh"
exec "$aftermath_python" -m aftermath_kv.data.prepare "$@"
