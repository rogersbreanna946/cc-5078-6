#!/usr/bin/env bash
# Fetch the shared libraries headless Chromium needs, without root.
# Extracts into .browser-libs/ ; used via LD_LIBRARY_PATH by e2e/playwright.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/.browser-libs"
DEBDIR="$ROOT/.browser-libs-debs"
mkdir -p "$DEST" "$DEBDIR" "$ROOT/.apt/lists/partial" "$ROOT/.apt/cache/archives/partial"
APT=(apt-get -o Dir::State::Lists="$ROOT/.apt/lists" -o Dir::Cache="$ROOT/.apt/cache" -o Dir::State::status="$ROOT/.apt/dpkg.status")
"${APT[@]}" update >/dev/null
PKGS="libnspr4 libnss3 libdbus-1-3 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libxkbcommon0 libasound2 libatspi2.0-0 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 libexpat1 libpango-1.0-0 libcairo2 libpixman-1-0 libfontconfig1 libfreetype6 libpng16-16 libx11-6 libxcb1 libxext6 libxi6 libxtst6 libglib2.0-0 libgraphite2-3 libharfbuzz0b libthai0 libdatrie1 libfribidi0 libbsd0 libmd0 libselinux1 libpcre2-8-0 libffi8 libglvnd0 libegl1 libgles2 libopengl0 libwayland-client0 libwayland-server0 libxrender1 libx11-xcb1"
( cd "$DEBDIR" && "${APT[@]}" download $PKGS >/dev/null )
for f in "$DEBDIR"/*.deb; do dpkg-deb -x "$f" "$DEST"; done
echo "Libraries extracted to $DEST"
