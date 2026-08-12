#!/usr/bin/env bash
# Install/repair PyQt6 for the desktop app.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Removing PySide6 (conflicts with PyQt6 on some macOS setups)..."
pip uninstall -y PySide6 PySide6-Essentials PySide6-Addons shiboken6 >/dev/null 2>&1 || true

echo "Installing PyQt6==6.9.1..."
pip install --no-cache-dir "PyQt6==6.9.1"

# macOS: pip marks plugin dylibs UF_HIDDEN; Qt's scanner skips them.
python - <<'PY'
from pathlib import Path
import PyQt6, subprocess
plugins = Path(PyQt6.__file__).resolve().parent / "Qt6" / "plugins"
subprocess.run(["chflags", "-R", "nohidden", str(plugins)], check=False)
print("Unhid Qt plugins:", plugins)
PY

echo "Smoke-testing Cocoa..."
python - <<'PY'
import sys
from qt_boot import create_qapplication
app = create_qapplication()
print("SUCCESS", app.platformName())
PY

echo
echo "OK — now run:  python app.py"
