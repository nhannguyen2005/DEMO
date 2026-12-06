"""Pytest global fixtures and headless Qt configuration."""

from __future__ import annotations

import os

# Keep PySide6 UI tests completely headless so they never flash windows on desktop.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

