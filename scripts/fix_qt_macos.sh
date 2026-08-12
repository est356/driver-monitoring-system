#!/usr/bin/env bash
# Repair PySide6 cocoa plugin issues on macOS.
# Run from the project root:
#   bash scripts/fix_qt_macos.sh

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -d .venv ]]; then
  echo "No .venv found. Create one with: python3.12 -m venv .venv"
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "Python: $(python --version) ($(python -c 'import platform; print(platform.machine())'))"

echo "Removing duplicate opencv-python (keep opencv-contrib-python for MediaPipe)..."
pip uninstall -y opencv-python >/dev/null 2>&1 || true

echo "Reinstalling PySide6==6.9.1 (needed on macOS 26+)..."
pip uninstall -y PySide6 PySide6-Essentials PySide6-Addons shiboken6 >/dev/null 2>&1 || true
pip install --force-reinstall --no-cache-dir "PySide6==6.9.1"

echo "Clearing quarantine flags on PySide6 (may warn; OK)..."
xattr -cr .venv/lib/python3.12/site-packages/PySide6 2>/dev/null || true

echo "Minimal Qt test..."
python - <<'PY'
import sys
from pathlib import Path
import os
import PySide6
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

root = Path(PySide6.__file__).resolve().parent
qt_lib = root / "Qt" / "lib"
plugins = root / "Qt" / "plugins"
os.environ["DYLD_FRAMEWORK_PATH"] = str(qt_lib)
os.environ["QT_PLUGIN_PATH"] = str(plugins)
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
QCoreApplication.setLibraryPaths([str(plugins)])

app = QApplication(sys.argv)
print("SUCCESS platform =", app.platformName())
PY

echo
echo "If SUCCESS above, run:  python app.py"
echo "Use Terminal.app (not an IDE sandbox) if it still aborts."
