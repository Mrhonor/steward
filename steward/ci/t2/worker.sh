#!/bin/bash
set -eo pipefail
umask 077
export HOME="$PWD" TMPDIR="$PWD/temp" ASCEND_PROCESS_LOG_PATH="$PWD/ascend/log"
mkdir -p "$TMPDIR" "$PWD/shm" "$PWD/episode"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
source /usr/local/Ascend/cann-8.5.2/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0 NPU_DEVICE=0
export STEWARD_NPU_TEX_VENDOR=/opt/steward-ci-t2/vendor ASCEND_CUSTOM_OPP_PATH=/opt/steward-ci-t2/vendor
export LD_LIBRARY_PATH="/opt/steward-ci-t2/vendor/op_api/lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/opt/steward-ci-t2/py/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/opt/steward-ci-t2/npu/src"
export STEWARD_NPU_TEX_MEMORY_FRACTION=0.22 STEWARD_NPU_HBM_BUDGET_MB=13500
export ASCEND_SLOG_PRINT_TO_STDOUT=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /opt/steward-ci-t2/py/bin/python3.11 -u /opt/steward-ci-t2/render.py "$@"
