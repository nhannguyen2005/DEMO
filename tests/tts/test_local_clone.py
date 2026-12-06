"""Tests for GpuLock serialization, Zero-Shot ref audio prep, LocalZeroShot, and LocalRVC."""

from __future__ import annotations

import io
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.core.gpu_lock import GpuLock
from src.core.models import WordTiming
from src.tts.base import SynthesisRequest, SynthesisResult, TTSError, VoiceInfo
from src.tts.providers.local_rvc import LocalRVCTTSProvider
from src.tts.providers.local_zeroshot import LocalZeroShotTTSProvider, prepare_reference_audio
from src.tts.worker_client import WorkerManager

_AUDIO_STUB_WORKER = """
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    rid, cmd, payload = req["id"], req["cmd"], req.get("payload", {})
    if cmd == "ping":
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"worker": "audio_stub", "device": "cuda:0", "backends": ["stub"]}}), flush=True)
    elif cmd in ("convert", "synthesize"):
        out = Path(payload["output_wav"])
        out.parent.mkdir(parents=True, exist_ok=True)
        t = np.linspace(0.0, 0.3, 7200, endpoint=False, dtype=np.float32)
        sf.write(str(out), 0.25 * np.sin(2.0 * np.pi * 520.0 * t), 24000, subtype="PCM_16", format="WAV")
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"output_wav": str(out), "sample_rate": 24000, "duration_ms": 300}}), flush=True)
    elif cmd == "shutdown":
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"bye": True}}), flush=True)
        sys.exit(0)
"""


def _write_wav(path: Path, samples: np.ndarray, sr: int = 24000) -> None:
    sf.write(str(path), samples.astype(np.float32), sr, subtype="PCM_16", format="WAV")


def test_gpu_lock_strictly_serializes_concurrent_gpu_tasks() -> None:
    lock = GpuLock()
    active_now = 0
    max_concurrent = 0
    observed_owners: list[str | None] = []
    lock.add_listener(observed_owners.append)

    def task(owner: str) -> None:
        nonlocal active_now, max_concurrent
        with lock.lease(owner):
            active_now += 1
            max_concurrent = max(max_concurrent, active_now)
            time.sleep(0.05)
            active_now -= 1

    t1 = threading.Thread(target=task, args=("local_rvc",))
    t2 = threading.Thread(target=task, args=("local_zeroshot",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert max_concurrent == 1
    assert not lock.is_busy
    assert "local_rvc" in observed_owners
    assert "local_zeroshot" in observed_owners
    assert observed_owners[-1] is None


def test_prepare_reference_audio_trims_silence_clamps_and_rejects_too_short(tmp_path: Path) -> None:
    sr = 24000
    # 1s leading silence + 5s tone + 1s trailing silence -> trims near 5.2s
    silence = np.zeros(sr, dtype=np.float32)
    t = np.linspace(0.0, 5.0, sr * 5, endpoint=False, dtype=np.float32)
    voice = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    padded_path = tmp_path / "sample_padded.wav"
    _write_wav(padded_path, np.concatenate([silence, voice, silence]), sr=sr)

    prepared, dur_ms = prepare_reference_audio(padded_path, tmp_path / "cache")
    assert prepared.is_file()
    assert 4800 <= dur_ms <= 5500

    # Too short (1s) must fail cleanly.
    short_path = tmp_path / "too_short.wav"
    _write_wav(short_path, voice[:sr], sr=sr)
    with pytest.raises(TTSError, match="quá ngắn"):
        prepare_reference_audio(short_path, tmp_path / "cache")

    # Too long (35s) is automatically clamped to 30s.
    long_voice = np.tile(voice, 7)  # 35s
    long_path = tmp_path / "long_sample.wav"
    _write_wav(long_path, long_voice, sr=sr)
    _, clamped_ms = prepare_reference_audio(long_path, tmp_path / "cache", max_duration_sec=30.0)
    assert clamped_ms <= 30_100


class _FakeEdgeBase:
    id = "edge_tts"
    display_name = "Fake Edge"
    requires_api_key = False
    supports_word_timings = True
    requires_gpu = False

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="vi-VN-NamMinhNeural", name="Nam Minh")]

    def check_credentials(self) -> tuple[bool, str]:
        return True, "OK"

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        t = np.linspace(0.0, 0.3, 7200, endpoint=False, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, 0.2 * np.sin(2.0 * np.pi * 300.0 * t), 24000, subtype="PCM_16", format="WAV")
        return SynthesisResult(
            audio_bytes=buf.getvalue(),
            audio_format="wav",
            sample_rate=24000,
            word_timings=[
                WordTiming(word="Xin", start_ms=0, end_ms=140),
                WordTiming(word="chào", start_ms=150, end_ms=300),
            ],
        )


def test_local_zeroshot_and_local_rvc_providers_end_to_end_with_stub_workers(tmp_path: Path) -> None:
    stub = tmp_path / "audio_stub.py"
    stub.write_text(_AUDIO_STUB_WORKER, encoding="utf-8")

    gpu_lock = GpuLock()
    workers = WorkerManager(
        tmp_path,
        command_overrides={
            "tts_clone": [sys.executable, str(stub)],
            "rvc": [sys.executable, str(stub)],
        },
    )

    # Create valid 5s reference audio and dummy RVC .pth + .index files
    t = np.linspace(0.0, 5.0, 24000 * 5, endpoint=False, dtype=np.float32)
    ref_wav = tmp_path / "ref_voice.wav"
    _write_wav(ref_wav, 0.25 * np.sin(2.0 * np.pi * 240.0 * t), sr=24000)

    pth_file = tmp_path / "voice.pth"
    index_file = tmp_path / "voice.index"
    pth_file.write_bytes(b"FAKE_PTH")
    index_file.write_bytes(b"FAKE_IDX")

    try:
        zs = LocalZeroShotTTSProvider(workers, gpu_lock, cache_dir=tmp_path / "cache")
        zs_res = zs.synthesize_segment(
            SynthesisRequest(
                text="Đêm khuya thanh vắng.",
                voice_id="f5_tts_vn",
                extra={"reference_audio_path": str(ref_wav), "zeroshot_backend": "f5_tts_vn"},
            )
        )
        assert zs_res.audio_format == "wav"
        assert zs_res.audio_bytes.startswith(b"RIFF")

        rvc = LocalRVCTTSProvider(workers, gpu_lock, base_provider=_FakeEdgeBase())
        with pytest.raises(TTSError, match=r"\.pth"):
            rvc.synthesize_segment(
                SynthesisRequest(text="Test", voice_id="vi-VN-NamMinhNeural", extra={})
            )

        rvc_res = rvc.synthesize_segment(
            SynthesisRequest(
                text="Xin chào",
                voice_id="vi-VN-NamMinhNeural",
                extra={
                    "rvc_model_path": str(pth_file),
                    "rvc_index_path": str(index_file),
                    "rvc_pitch_shift": -2,
                    "rvc_index_rate": 0.6,
                },
            )
        )
        assert rvc_res.audio_format == "wav"
        assert rvc_res.audio_bytes.startswith(b"RIFF")
        # Crucial MMO invariant: EdgeTTS WordBoundary timings survive RVC conversion 1:1.
        assert [(w.word, w.start_ms, w.end_ms) for w in rvc_res.word_timings] == [
            ("Xin", 0, 140),
            ("chào", 150, 300),
        ]
    finally:
        workers.shutdown_all()

