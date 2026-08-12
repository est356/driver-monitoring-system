"""Qt application bootstrap (PyQt6).

macOS quirk (esp. Apple Silicon + pip wheels)
--------------------------------------------
Pip-installed ``PyQt6-Qt6`` plugin dylibs often get the filesystem ``UF_HIDDEN``
flag (via ``com.apple.provenance``). Qt6's plugin scanner skips hidden files, so
you get::

    Could not find the Qt platform plugin "cocoa" in ""

even though ``libqcocoa.dylib`` is on disk. Fix: ``chflags -R nohidden`` on the
plugins tree before creating ``QApplication``.

Do **not** force ``QT_QPA_PLATFORM_PLUGIN_PATH`` unless needed — overriding it
can make a healthy install fail on some setups.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QApplication


def _clear_stale_qt_env() -> None:
    """Remove inherited Qt paths that break plugin discovery."""
    for key in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QTDIR"):
        value = os.environ.get(key)
        if value is None:
            continue
        if value.strip() == "":
            os.environ.pop(key, None)
            continue
        if "PySide6" in value:
            os.environ.pop(key, None)
            continue
        if not Path(value).exists():
            os.environ.pop(key, None)


def _unhide_qt_plugins() -> Path | None:
    """Clear UF_HIDDEN on PyQt6 plugins so Qt can see libqcocoa.dylib."""
    try:
        import PyQt6
    except ImportError:
        return None

    plugins = Path(PyQt6.__file__).resolve().parent / "Qt6" / "plugins"
    if not plugins.is_dir():
        return None

    # Idempotent; cheap compared to a failed GUI launch.
    subprocess.run(
        ["chflags", "-R", "nohidden", str(plugins)],
        check=False,
        capture_output=True,
    )
    return plugins


def create_qapplication(argv: list[str] | None = None) -> QApplication:
    """Create and return a ``QApplication`` instance."""
    _clear_stale_qt_env()
    _unhide_qt_plugins()

    from PyQt6.QtWidgets import QApplication

    if argv is None:
        argv = sys.argv
    return QApplication(argv)
