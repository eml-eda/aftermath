#!/usr/bin/env bash
# Fast checks only: no model downloads, training runs, environment sync or GPU work.
source "$(dirname -- "$0")/_python.sh"
cd "$repo_dir"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$aftermath_python" -m ruff check src tests
"$aftermath_python" -m pytest
"$aftermath_python" -m aftermath_kv.smoke
"$aftermath_python" -m aftermath_kv.reproduce short --dry-run
