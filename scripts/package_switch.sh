#!/usr/bin/env bash
# Build the installable SD-card ZIP and SHA256SUMS for the Switch release.
#
# Usage (from anywhere):   ./scripts/package_switch.sh
# Output:                  dist/TegraNova-Switch-v<version>.zip
#                          dist/SHA256SUMS
#
# The ZIP contains switch/TegraNova/... exactly as it must be extracted onto
# the root of the SD card. It never touches the NROs themselves and never
# modifies the SD card.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="$(sed -n 's/^#define TN_VERSION_STRING "\(.*\)"/\1/p' include/tn/version.hpp | head -n1)"
[ -n "${VERSION:-}" ] || { echo "error: cannot read TN_VERSION_STRING from include/tn/version.hpp" >&2; exit 1; }

APP_NRO="dist/switch/TegraNova.nro"
DIAG_NRO="dist/switch/TegraNovaDiag.nro"
[ -f "$APP_NRO" ]  || APP_NRO="switch/app/TegraNova.nro"
[ -f "$DIAG_NRO" ] || DIAG_NRO="switch/diag/TegraNovaDiag.nro"
[ -f "$APP_NRO" ]  || { echo "error: TegraNova.nro missing (build switch/app first)" >&2; exit 1; }
[ -f "$DIAG_NRO" ] || { echo "error: TegraNovaDiag.nro missing (build switch/diag first)" >&2; exit 1; }

NAME="TegraNova-Switch-v${VERSION}"
STAGE="dist/pkg/${NAME}"
ZIP="dist/${NAME}.zip"
rm -rf "$STAGE" "$ZIP"
mkdir -p "$STAGE/switch/TegraNova" "$STAGE/docs"

cp "$APP_NRO"  "$STAGE/switch/TegraNova/TegraNova.nro"
cp "$DIAG_NRO" "$STAGE/switch/TegraNova/TegraNovaDiag.nro"

# Empty SD folder tree. .gitkeep keeps the folders inside the ZIP; the app
# creates missing folders at startup as well, so this is a convenience only.
for d in \
    config \
    models models/llm models/diffusion models/video models/vision models/embeddings \
    loras loras/llm loras/image loras/video \
    vae controlnet upscalers extensions workflows chats \
    outputs outputs/images outputs/videos outputs/frames \
    cache downloads benchmarks logs diagnostics; do
    mkdir -p "$STAGE/switch/TegraNova/$d"
    : > "$STAGE/switch/TegraNova/$d/.gitkeep"
done

[ -f README.md ] && cp README.md "$STAGE/README.md"
mkdir -p "$STAGE/data/brand"
cp data/brand/readme-banner.jpg "$STAGE/data/brand/readme-banner.jpg"
for f in docs/README_DE.md docs/INSTALL_DE.md docs/TROUBLESHOOTING_DE.md docs/MODEL_DOWNLOAD_DE.md docs/MODEL_LIBRARY.md docs/CLOUD_CHAT.md docs/LOCAL_WORKFLOWS.md; do
    [ -f "$f" ] && cp "$f" "$STAGE/docs/$(basename "$f")" || true
done
# Licence texts travel with the binaries: GPL requires the licence to accompany
# the distribution, and the OFL/stb notices cover the embedded font and headers.
mkdir -p "$STAGE/licenses"
[ -f LICENSE ] && cp LICENSE "$STAGE/LICENSE"
[ -f THIRD_PARTY_NOTICES.md ] && cp THIRD_PARTY_NOTICES.md "$STAGE/THIRD_PARTY_NOTICES.md"
[ -f data/fonts/OFL.txt ] && cp data/fonts/OFL.txt "$STAGE/licenses/Inter-OFL-1.1.txt"
[ -f third_party/stb/LICENSE.stb ] && cp third_party/stb/LICENSE.stb "$STAGE/licenses/stb-LICENSE.txt"

cp third_party/deko3d/LICENSE "$STAGE/licenses/deko3d-LICENSE.txt"

have_zip=0
command -v zip >/dev/null 2>&1 && have_zip=1
if [ "$have_zip" -eq 1 ]; then
    (cd "$STAGE" && zip -qr "$ROOT/$ZIP" .)
else
    PY=""
    command -v python3 >/dev/null 2>&1 && PY=python3
    [ -z "$PY" ] && command -v py >/dev/null 2>&1 && PY="py -3"
    [ -z "$PY" ] && command -v python >/dev/null 2>&1 && PY=python
    [ -n "$PY" ] || { echo "error: neither zip nor python found" >&2; exit 1; }
    "$PY" - "$STAGE" "$ZIP" <<'PYEOF'
import os, sys, zipfile
stage, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for base, dirs, files in os.walk(stage):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(base, name)
            z.write(full, os.path.relpath(full, stage))
PYEOF
fi

# SHA256SUMS over the archive and both NROs.
# Paths are relative to dist/, so `cd dist && sha256sum -c SHA256SUMS` works.
sha_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        PY=""
        command -v python3 >/dev/null 2>&1 && PY=python3
        [ -z "$PY" ] && command -v py >/dev/null 2>&1 && PY="py -3"
        "$PY" -c 'import hashlib,sys;h=hashlib.sha256();[h.update(c) for c in iter(lambda: open(sys.argv[1],"rb").read(1<<20),b"")];print(h.hexdigest())' "$1"
    fi
}
{
    printf '%s  %s\n' "$(sha_of "$ZIP")" "$(basename "$ZIP")"
    printf '%s  %s\n' "$(sha_of "$APP_NRO")" "${APP_NRO#dist/}"
    printf '%s  %s\n' "$(sha_of "$DIAG_NRO")" "${DIAG_NRO#dist/}"
} > dist/SHA256SUMS

echo "package: $ZIP"
echo "nro app: $APP_NRO"
echo "nro diag: $DIAG_NRO"
echo "sums:    dist/SHA256SUMS"
echo "contents:"
(cd "$STAGE" && find . -type f | sort | sed 's#^\./#  #')
