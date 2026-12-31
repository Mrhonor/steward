#!/usr/bin/env bash
# Create empty local Cordis layers alongside the shared tool profile. No account or network.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
# The per-episode profile manifest supplies the headless and Steward bundles.
# Use empty user layers instead of copying a developer's private DSH profile.
test -s profile/tools.yml
if [[ -e profile/cordis.yml || -e profile/cordis.patch.yml ]]; then
    echo "Local Cordis configuration already exists in profile/" >&2
    exit 1
fi
set -o noclobber
printf '[]\n' > profile/cordis.yml
printf '[]\n' > profile/cordis.patch.yml
