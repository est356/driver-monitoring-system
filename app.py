"""Desktop entrypoint for the Driver Monitoring System (PyQt6).

Run::

    source .venv/bin/activate
    python app.py
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    """Boot Qt, then show the main window."""
    from qt_boot import create_qapplication

    app = create_qapplication()
    app.setApplicationName("Driver Monitoring System")
    app.setOrganizationName("DriverMonitoring")
    app.setStyle("Fusion")

    style_path = Path(__file__).resolve().parent / "assets" / "theme.qss"
    if style_path.is_file():
        app.setStyleSheet(style_path.read_text(encoding="utf-8"))

    from ui.main_window import MainWindow

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
