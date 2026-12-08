#!/usr/bin/env bash
# Build dist/OpenCloak.app (macOS). Drag it to Applications to install.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --group app pyinstaller packaging/opencloak.spec --noconfirm --distpath dist --workpath build
echo "built dist/OpenCloak.app"
