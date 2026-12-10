#!/usr/bin/env bash
# Cross-compile the Switch NRO through WSL + devkitPro and refresh dist/switch.
#
# Usage:  ./scripts/build_switch.sh [--no-dist]
#
# devkitPro's make cannot handle spaces in the working directory, so the tree is
# mirrored into /root/tnbuild (space free) and built there. The resulting NRO is
# copied back to dist/switch/TegraNova.nro.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BUILD_ROOT="${TN_SWITCH_BUILD_ROOT:-/root/tnbuild}"
DIST_NRO="dist/switch/TegraNova.nro"

WSL_USER="${TN_WSL_USER:-root}"
WSL_DISTRO="${TN_WSL_DISTRO:-Ubuntu}"

echo "[build_switch] syncing -> $BUILD_ROOT (wsl: $WSL_DISTRO)"
wsl -u "$WSL_USER" -d "$WSL_DISTRO" -- bash -lc "
set -e
mkdir -p '$BUILD_ROOT'
rsync -a --delete \
  --exclude 'build/' --exclude 'dist/' --exclude '.git/' --exclude 'test-scratch/' \
  '/mnt/c/Users/Win11 Pro/Projects/ChatSwitch/TegraNova/' '$BUILD_ROOT/'
"

echo "[build_switch] compiling"
wsl -u "$WSL_USER" -d "$WSL_DISTRO" -- bash -lc "
set -e
export DEVKITPRO=/opt/devkitpro
export PORTLIBS_PATH=\$DEVKITPRO/portlibs
export PATH=\"\$DEVKITPRO/tools/bin:\$DEVKITPRO/devkitA64/bin:\$PATH\"
cd '$BUILD_ROOT/switch/app'
make -j\"\$(nproc)\" 2>&1 | tail -n 40
"

mkdir -p dist/switch
wsl -u "$WSL_USER" -d "$WSL_DISTRO" -- bash -lc "cat '$BUILD_ROOT/switch/app/TegraNova.nro'" > "$DIST_NRO"
SIZE=$(wc -c < "$DIST_NRO")
SHA=$(sha256sum "$DIST_NRO" | cut -d' ' -f1)
echo "[build_switch] nro: $DIST_NRO ($SIZE bytes)"
echo "[build_switch] sha256: $SHA"

if [ "${1:-}" != "--no-dist" ]; then
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$SHA  switch/TegraNova.nro" > dist/SHA256SUMS.nro
  fi
fi
