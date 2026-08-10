"""Desktop entrypoint for the Driver Monitoring System.

Run from the project root (venv activated)::

    pip install -r requirements.txt
    python app.py

Prefer **Python 3.12 or 3.13** on macOS (see README). Python 3.14 often fails
to load Qt's Cocoa platform plugin with current PySide6 wheels.

Important import order
----------------------
``QApplication`` must be constructed **before** importing OpenCV (``cv2``),
which is pulled in by ``ui.main_window`` → the CV stack. Importing ``cv2``
first can leave Qt unable to load the ``cocoa`` platform plugin on macOS.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _configure_qt_plugins() -> None:
    """Point Qt at PySide6's bundled plugins (belt-and-suspenders on macOS)."""
    import PySide6
    from PySide6.QtCore import QCoreApplication

    plugins = Path(PySide6.__file__).resolve().parent / "Qt" / "plugins"
    os.environ["QT_PLUGIN_PATH"] = str(plugins)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugins / "platforms")
    QCoreApplication.setLibraryPaths([str(plugins)])


def _load_stylesheet() -> str:
    style_path = Path(__file__).resolve().parent / "assets" / "theme.qss"
    if not style_path.is_file():
        return ""
    return style_path.read_text(encoding="utf-8")


def main() -> int:
    """Create the Qt application and show the main window."""
    _configure_qt_plugins()

    from PySide6.QtWidgets import QApplication

    # Construct QApplication BEFORE importing modules that import cv2.
    app = QApplication(sys.argv)
    app.setApplicationName("Driver Monitoring System")
    app.setOrganizationName("DriverMonitoring")
    app.setStyle("Fusion")

    stylesheet = _load_stylesheet()
    if stylesheet:
        app.setStyleSheet(stylesheet)

    from ui.main_window import MainWindow  # noqa: WPS433 — delayed on purpose

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
