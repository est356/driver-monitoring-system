#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "=== diagnose_qt ==="
python - <<'PY'
import os, platform, sys
from pathlib import Path
print("python", sys.version)
print("machine", platform.machine())
import PySide6
root = Path(PySide6.__file__).resolve().parent
platforms = root / "Qt" / "plugins" / "platforms"
cocoa = platforms / "libqcocoa.dylib"
print("PySide6", PySide6.__version__, "at", root)
print("cocoa exists", cocoa.is_file(), "->", cocoa)
print("env QT_QPA before", repr(os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")))
os.environ["QT_PLUGIN_PATH"] = str(root / "Qt" / "plugins")
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
os.environ["DYLD_FRAMEWORK_PATH"] = str(root / "Qt" / "lib")
from PySide6.QtCore import QCoreApplication, QLibraryInfo
QCoreApplication.setLibraryPaths([str(root / "Qt" / "plugins")])
print("PluginsPath", QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
print("env QT_QPA after", repr(os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")))
from PySide6.QtWidgets import QApplication
app = QApplication(sys.argv)
print("SUCCESS", app.platformName())
PY
