"""Structured logging configuration with automatic API-key redaction."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.core.secrets import SecretStore, redact_secrets


class SecretRedactingFilter(logging.Filter):
    """Redact API keys and bearer tokens before log records leave the process."""

    def __init__(self, secret_store: SecretStore | None = None) -> None:
        super().__init__()
        self._secret_store = secret_store

    def filter(self, record: logging.LogRecord) -> bool:
        extra = self._secret_store.active_secret_values() if self._secret_store else ()
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, extra)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a, extra) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v, extra) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(
    log_dir: Path | None = None,
    secret_store: SecretStore | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure application logging with secret redaction and optional rotating file."""
    root = logging.getLogger("audio_story_studio")
    root.setLevel(level)
    root.handlers.clear()

    redactor = SecretRedactingFilter(secret_store)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(redactor)
    root.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "app.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        root.addHandler(file_handler)

    return root

