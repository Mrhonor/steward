#!/usr/bin/env bash
# Source this file from the Python environment used for this checkout.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo "Use source scripts/activate-minimal.sh in the current shell." >&2
    exit 2
fi
STEWARD_SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
export STEWARD_SOURCE
export PYTHONPATH="$STEWARD_SOURCE/src:$STEWARD_SOURCE"
export STEWARD_EGO_ENGINE=stock STEWARD_ASSEMBLY_PROFILE=off
export STEWARD_PYTHON_BELIEF_MODE=python-only STEWARD_RGBD_ESTIMATOR=tracks
export STEWARD_RUNTIME_PLUGINS=1
