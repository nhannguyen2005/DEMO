"""Headless pytest-qt test for Tab 2 VoiceWorkspace synthesis, caching, and pacing updates."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
from pytestqt.qtbot import QtBot

from src.app.container import AppContainer
from src.core.models import Segment
from src.core.secrets import InMemorySecretBackend, SecretStore
from src.tts.base import SynthesisRequest, SynthesisResult, VoiceInfo
from src.ui.widgets.voice_workspace import VoiceWorkspace


class _FakeUIVoiceProvider:
    id = "edge_tts"
    display_name = "Fake EdgeTTS"
    requires_api_key = False
    supports_word_timings = False
    requires_gpu = False

    def __init__(self) -> None:
        self.call_count = 0

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="vi-VN-NamMinhNeural", name="Nam Minh")]

    def check_credentials(self) -> tuple[bool, str]:
        return True, "OK"

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        self.call_count += 1
        t = np.linspace(0.0, 0.25, 6000, endpoint=False, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, 0.2 * np.sin(2.0 * np.pi * 440.0 * t), 24000, subtype="PCM_16", format="WAV")
        return SynthesisResult(audio_bytes=buf.getvalue(), audio_format="wav", sample_rate=24000)


def test_voice_workspace_synthesizes_chapter_and_reuses_cache(
    qtbot: QtBot, tmp_path: Path
) -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    container = AppContainer.create_default(
        base_dir=tmp_path, secret_store=secrets, probe_hardware=False
    )
    project, project_dir = container.create_project("TTS UI Test")
    project.segments = [
        Segment(id="seg1", order=0, text="Đoạn mở đầu truyện.", pause_after_ms=400),
        Segment(id="seg2", order=1, text="Đoạn tiếp theo đầy kịch tính.", pause_after_ms=600),
    ]

    fake_provider = _FakeUIVoiceProvider()
    ws = VoiceWorkspace(container, provider_factory=lambda _pid: fake_provider)
    qtbot.addWidget(ws)

    assert ws._table.rowCount() == 2
    assert ws._table.item(0, 6).text() == "Chưa tạo"

    # First synthesis -> calls provider twice and produces work/narration.wav.
    ws.synthesize_all_segments()
    qtbot.waitUntil(lambda: not ws._running, timeout=5000)

    assert fake_provider.call_count == 2
    assert (project_dir / "work" / "narration.wav").is_file()
    assert (project_dir / "work" / "narration_timings.json").is_file()
    assert ws._play_full_btn.isEnabled()
    assert ws._table.item(0, 6).text() == "Cache OK"
    assert ws._table.item(1, 6).text() == "Cache OK"

    # Second run -> 0 new calls (100% cache hit).
    ws.synthesize_all_segments()
    qtbot.waitUntil(lambda: not ws._running, timeout=5000)
    assert fake_provider.call_count == 2
    assert "Cache hits: 2" in ws._status_label.text()

    # Pass 4 SubtitlePanel generates UTF-8 subtitles.srt and subtitles.ass directly from TTS timings.
    ws.subtitle_panel.generate_and_export_subtitles()
    qtbot.waitUntil(lambda: not ws.subtitle_panel._running, timeout=5000)
    assert (project_dir / "work" / "subtitles.srt").is_file()
    assert (project_dir / "work" / "subtitles.ass").is_file()
    assert ws.subtitle_panel._table.rowCount() >= 2
    assert "Đoạn mở đầu truyện." in (project_dir / "work" / "subtitles.ass").read_text(encoding="utf-8")


def test_voice_workspace_switches_rvc_and_zeroshot_controls(
    qtbot: QtBot, tmp_path: Path
) -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    container = AppContainer.create_default(
        base_dir=tmp_path, secret_store=secrets, probe_hardware=False
    )
    project, _ = container.create_project("Clone UI Controls Test")
    ws = VoiceWorkspace(container)
    qtbot.addWidget(ws)

    # Switch to RVC -> reveals .pth/.index + RVC tuning controls and persists config.
    rvc_idx = ws._provider_combo.findData("local_rvc")
    ws._provider_combo.setCurrentIndex(rvc_idx)
    ws._local_primary_edit.setText(r"D:\Voices\narrator.pth")
    ws._local_secondary_edit.setText(r"D:\Voices\narrator.index")
    ws._rvc_pitch_spin.setValue(-3)
    ws._rvc_index_rate_spin.setValue(0.65)

    assert project.tts_config.provider == "local_rvc"
    assert project.tts_config.clone_mode == "rvc"
    assert project.tts_config.rvc_model_path == r"D:\Voices\narrator.pth"
    assert project.tts_config.rvc_pitch_shift == -3
    assert project.tts_config.rvc_index_rate == 0.65

    # Switch to Zero-Shot -> reveals reference audio picker and saves backend.
    zs_idx = ws._provider_combo.findData("local_zeroshot")
    ws._provider_combo.setCurrentIndex(zs_idx)
    ws._local_primary_edit.setText(r"D:\Voices\ref_10s.wav")
    assert project.tts_config.provider == "local_zeroshot"
    assert project.tts_config.clone_mode == "zeroshot"
    assert project.tts_config.reference_audio_path == r"D:\Voices\ref_10s.wav"

