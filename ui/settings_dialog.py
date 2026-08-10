"""Settings dialog for the Driver Monitoring System UI.

Responsibility
--------------
Collect user preferences through a form. Applying those values to
``config.py`` / the camera worker is intentionally deferred — this dialog is
a complete UI shell with a stable API (``get_settings``) ready to hook up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True, slots=True)
class AppSettings:
    """User-editable settings captured by ``SettingsDialog``."""

    ear_threshold: float
    mar_threshold: float
    alert_delay_seconds: float
    camera_index: int
    theme: str  # "Light" or "Dark"


class SettingsDialog(QDialog):
    """Modal settings form.

    Usage
    -----
    >>> dialog = SettingsDialog(parent=window)
    >>> if dialog.exec() == QDialog.DialogCode.Accepted:
    ...     settings = dialog.get_settings()
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        initial: Optional[AppSettings] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.setObjectName("settingsDialog")
        self.setMinimumWidth(360)

        defaults = initial or AppSettings(
            ear_threshold=0.21,
            mar_threshold=0.65,
            alert_delay_seconds=1.5,
            camera_index=0,
            theme="Dark",
        )

        self._ear_spin = QDoubleSpinBox()
        self._ear_spin.setRange(0.05, 0.50)
        self._ear_spin.setSingleStep(0.01)
        self._ear_spin.setDecimals(2)
        self._ear_spin.setValue(defaults.ear_threshold)

        self._mar_spin = QDoubleSpinBox()
        self._mar_spin.setRange(0.10, 1.50)
        self._mar_spin.setSingleStep(0.05)
        self._mar_spin.setDecimals(2)
        self._mar_spin.setValue(defaults.mar_threshold)

        self._delay_spin = QDoubleSpinBox()
        self._delay_spin.setRange(0.2, 10.0)
        self._delay_spin.setSingleStep(0.1)
        self._delay_spin.setDecimals(1)
        self._delay_spin.setSuffix(" s")
        self._delay_spin.setValue(defaults.alert_delay_seconds)

        self._camera_spin = QSpinBox()
        self._camera_spin.setRange(0, 10)
        self._camera_spin.setValue(defaults.camera_index)

        self._theme_combo = QComboBox()
        self._theme_combo.addItems(["Light", "Dark"])
        theme_index = self._theme_combo.findText(defaults.theme)
        self._theme_combo.setCurrentIndex(max(0, theme_index))

        form = QFormLayout()
        form.setSpacing(12)
        form.addRow("EAR threshold", self._ear_spin)
        form.addRow("MAR threshold", self._mar_spin)
        form.addRow("Alert delay", self._delay_spin)
        form.addRow("Camera index", self._camera_spin)
        form.addRow("Theme", self._theme_combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def get_settings(self) -> AppSettings:
        """Return the current form values as an ``AppSettings`` instance."""
        return AppSettings(
            ear_threshold=float(self._ear_spin.value()),
            mar_threshold=float(self._mar_spin.value()),
            alert_delay_seconds=float(self._delay_spin.value()),
            camera_index=int(self._camera_spin.value()),
            theme=self._theme_combo.currentText(),
        )
