"""Pytest global fixtures and headless Qt configuration."""

from __future__ import annotations

import io
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.app.container import AppContainer
from src.core.secrets import InMemorySecretBackend, SecretStore

# Keep PySide6 UI tests completely headless so they never flash windows on desktop.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def in_memory_secrets() -> SecretStore:
    """Isolated SecretStore backed by in-memory storage (never touches Windows keyring)."""
    return SecretStore(backend=InMemorySecretBackend())


@pytest.fixture
def app_container(tmp_path: Path, in_memory_secrets: SecretStore) -> AppContainer:
    """Isolated AppContainer rooted in tmp_path with hardware probing disabled."""
    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=in_memory_secrets,
        probe_hardware=False,
    )
    yield container
    container.shutdown()


@pytest.fixture
def make_wav_bytes() -> Callable[..., bytes]:
    """Factory creating synthetic mono PCM16 WAV payloads for fast deterministic tests."""

    def _factory(
        duration_sec: float = 0.25,
        sample_rate: int = 24000,
        freq_hz: float = 440.0,
        amplitude: float = 0.25,
    ) -> bytes:
        n_samples = max(1, int(round(sample_rate * duration_sec)))
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
        samples = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, subtype="PCM_16", format="WAV")
        return buf.getvalue()

    return _factory
