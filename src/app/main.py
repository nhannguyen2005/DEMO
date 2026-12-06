"""Application entry point for Audio Story Studio."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from src.app.container import AppContainer
from src.core.logging_setup import configure_logging
from src.ui.main_window import MainWindow


def load_stylesheet() -> str:
    theme_path = Path(__file__).with_name("theme.qss")
    if theme_path.is_file():
        return theme_path.read_text(encoding="utf-8")
    return ""


def main(argv: list[str] | None = None) -> int:
    base_dir = Path.cwd()
    container = AppContainer.create_default(base_dir=base_dir, probe_hardware=True)
    logger = configure_logging(
        log_dir=container.data_root_path() / "logs",
        secret_store=container.secret_store,
    )
    logger.info(
        "Starting Audio Story Studio (ffmpeg_ok=%s, gpu=%s)",
        container.hardware.ffmpeg_ok,
        container.hardware.gpu_name or "CPU",
    )

    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Audio Story Studio")
    app.setOrganizationName("AudioStoryStudio")

    qss = load_stylesheet()
    if qss:
        app.setStyleSheet(qss)

    window = MainWindow(container)
    window.show()
    exit_code = app.exec()
    logging.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

