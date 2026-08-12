#!/usr/bin/env bash
# Launch with a clean Qt env + the venv interpreter.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
PLUGINS="${ROOT}/.venv/lib/python3.12/site-packages/PyQt6/Qt6/plugins"

# Clear stale QT_* from earlier debugging. Do not force new plugin paths.
unset QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH QTDIR QT_QPA_PLATFORM || true

# macOS: pip wheels often mark plugin dylibs UF_HIDDEN; Qt skips them.
if [[ -d "$PLUGINS" ]]; then
  chflags -R nohidden "$PLUGINS" 2>/dev/null || true
fi

cd "$ROOT"
exec "$PY" app.py
