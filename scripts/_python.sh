#!/usr/bin/env bash
# Sourced by launchers; never installs packages or mutates an existing environment.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${AFTERMATH_PYTHON:-}" ]]; then
  aftermath_python="$AFTERMATH_PYTHON"
elif [[ -n "${STIEF_PYTHON:-}" ]]; then
  aftermath_python="$STIEF_PYTHON"
elif [[ -x "$repo_dir/.venv/bin/python" ]]; then
  aftermath_python="$repo_dir/.venv/bin/python"
else
  aftermath_python=python3
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export AFTERMATH_LOGGER="${AFTERMATH_LOGGER-${STIEF_LOGGER-none}}"
