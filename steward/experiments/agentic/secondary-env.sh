# Sourced by boot.sh for a second worker's trials. Keep the normal per-trial
# setup (including any argument rewriting), then override its port block.
source "${RSI_PRIMARY_CONFIG:?}"
export RSI_PORT_BASE="${RSI_SECONDARY_BASE:?}"
export STEWARD_NPU_TEX_CACHE="$root/render/cache-extra"
export STEWARD_NPU_TEX_MEMORY_FRACTION="${RSI_SECONDARY_MEMORY_FRACTION:-0.25}"
