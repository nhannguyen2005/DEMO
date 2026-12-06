"""Tests for BatchRunner checkpoint resume (zero API re-billing), GPU lock, and real 3-chapter render."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from src.ai.gemini_client import GenerationResult
from src.ai.pipeline import ScriptPipeline
from src.batch.db import BatchDatabase
from src.batch.runner import BatchRunner
from src.batch.template import BatchTemplate, save_template
from src.core.cache import CacheManager
from src.core.config import resolve_ffmpeg_paths
from src.core.gpu_lock import GpuLock
from src.core.models import Project, WordTiming
from src.core.project_store import ProjectStore
from src.core.secrets import InMemorySecretBackend, SecretStore
from src.tts.base import SynthesisRequest, SynthesisResult, VoiceInfo
from src.video.encoder import RenderResult, VideoEncoder
from src.video.filtergraph import RenderSpec


class _CountingFakeGenerator:
    """Deterministic fake Gemini generator counting every API invocation."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        self.calls.append(prompt[:40])
        if "JSON" in prompt or "glossary" in prompt.lower() or "từ điển" in prompt.lower():
            return GenerationResult(text="[]", model=model, input_tokens=10, output_tokens=5)
        if "[pause:" in prompt or "trau chuốt" in system_instruction.lower():
            return GenerationResult(
                text="Đêm khuya thanh vắng. [pause:0.4s] Vương Lâm bước vào sơn môn.",
                model=model,
                input_tokens=15,
                output_tokens=15,
            )
        return GenerationResult(
            text="Đêm khuya thanh vắng, Vương Lâm chậm rãi bước vào sơn môn.",
            model=model,
            input_tokens=15,
            output_tokens=15,
        )


class _CountingFakeTTSProvider:
    id = "edge_tts"
    display_name = "Fake EdgeTTS"
    supports_word_timings = True
    requires_gpu = False

    def __init__(self, wav_factory: Callable[..., bytes]) -> None:
        self._wav_factory = wav_factory
        self.calls: list[str] = []

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="vi-VN-NamMinhNeural", name="Nam Minh", locale="vi-VN")]

    def synthesize_segment(self, request: SynthesisRequest) -> SynthesisResult:
        self.calls.append(request.text)
        wav = self._wav_factory(duration_sec=0.6, sample_rate=48000)
        words = request.text.split()
        step = max(80, 600 // max(1, len(words)))
        timings = [
            WordTiming(word=w, start_ms=i * step, end_ms=(i + 1) * step)
            for i, w in enumerate(words)
        ]
        return SynthesisResult(
            audio_bytes=wav,
            audio_format="wav",
            sample_rate=48000,
            duration_ms=600,
            word_timings=timings,
        )


class _FlakySecretFakeEncoder(VideoEncoder):
    """Fails once on chapter 1 with a secret-bearing error to verify redaction & zero-rebill resume."""

    def __init__(self, gpu_lock: GpuLock, secret_token: str) -> None:
        super().__init__(ffmpeg_path="fake", gpu_lock=gpu_lock)
        self._secret_token = secret_token
        self.fail_next = True
        self.render_calls = 0

    def render(
        self,
        spec: RenderSpec,
        *,
        progress_cb: Callable | None = None,
        cancel_check: Callable[[], bool] | None = None,
        allow_cpu_fallback: bool = True,
    ) -> RenderResult:
        self.render_calls += 1
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError(f"Simulated render crash leaking {self._secret_token}")
        with self._gpu_lock.lease("fake_nvenc"):
            spec.output_path.parent.mkdir(parents=True, exist_ok=True)
            spec.output_path.write_bytes(b"FAKE-MP4-DATA")
        return RenderResult(
            output_path=spec.output_path,
            duration_ms=1200,
            elapsed_sec=0.05,
            codec_used="h264_nvenc",
            fell_back_to_cpu=False,
        )


def test_batch_runner_crash_resume_does_not_rebill_ai_or_tts_and_redacts_errors(
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    secret_val = "AIzaSyBatchLeakTestKey123456789012345"
    secrets = SecretStore(backend=InMemorySecretBackend())
    secrets.set_gemini_keys([secret_val])

    db = BatchDatabase(tmp_path / "data" / "queue.db")
    store = ProjectStore()
    cache = CacheManager(tmp_path / "cache")
    gpu_lock = GpuLock()

    tpl = BatchTemplate(name="Resume Test", export_modes=["16:9"])
    tpl.export_preset.codec = "libx264"
    tpl_path = tmp_path / "tpl.json"
    save_template(tpl, tpl_path)

    ch1 = tmp_path / "ch_01.txt"
    ch1.write_text("第一章 仙路开启\n王林推开大门。", encoding="utf-8")

    fake_gen = _CountingFakeGenerator()
    fake_tts = _CountingFakeTTSProvider(make_wav_bytes)
    flaky_enc = _FlakySecretFakeEncoder(gpu_lock, secret_val)

    runner = BatchRunner(
        db,
        projects_root=tmp_path / "projects",
        project_store=store,
        cache_manager=cache,
        secret_store=secrets,
        gpu_lock=gpu_lock,
        pipeline_factory=lambda: ScriptPipeline(fake_gen, cache=cache),
        tts_provider_factory=lambda _pid: fake_tts,
        encoder_factory=lambda: flaky_enc,
        apply_loudnorm=False,
    )

    try:
        job_id, items = runner.enqueue_chapters(
            job_name="Crash Resume Job",
            template_path=tpl_path,
            chapters=[(1, "Chương 01", ch1)],
        )

        # First run: succeeds through TRANSLATED -> REWRITTEN -> POLISHED -> TTS_DONE -> SUB_DONE,
        # then fails during RENDERED!
        summary1 = runner.run_job(job_id)
        assert summary1.final_status == "FAILED"
        assert summary1.failed_count == 1

        failed_item = db.get_item(items[0].id)
        assert failed_item is not None
        assert failed_item.stage == "SUB_DONE"
        assert failed_item.status == "FAILED"
        assert failed_item.retry_count == 1
        assert failed_item.error_message is not None
        assert secret_val not in failed_item.error_message
        assert "[REDACTED]" in failed_item.error_message

        ai_calls_before_retry = len(fake_gen.calls)
        tts_calls_before_retry = len(fake_tts.calls)
        assert ai_calls_before_retry > 0
        assert tts_calls_before_retry > 0

        # Retry failed chapter -> must start directly at SUB_DONE -> RENDERED with ZERO new AI/TTS calls!
        assert db.reset_failed_items_for_retry(job_id) == 1
        summary2 = runner.run_job(job_id)
        assert summary2.final_status == "COMPLETED"
        assert summary2.done_count == 1
        assert len(fake_gen.calls) == ai_calls_before_retry
        assert len(fake_tts.calls) == tts_calls_before_retry
        assert flaky_enc.render_calls == 2

        done_item = db.get_item(items[0].id)
        assert done_item is not None
        assert done_item.stage == "RENDERED"
        assert done_item.status == "DONE"
        assert done_item.output_video is not None
        out_path = Path(done_item.output_video)
        assert out_path.is_file()
        assert out_path.with_suffix(".srt").is_file()
    finally:
        db.close()


def test_batch_runner_gpu_lock_never_runs_two_gpu_tasks_in_parallel() -> None:
    gpu_lock = GpuLock()
    active = 0
    max_active = 0
    state_lock = threading.Lock()
    errors: list[Exception] = []

    def _gpu_worker(tag: str) -> None:
        nonlocal active, max_active
        try:
            for _ in range(3):
                with gpu_lock.lease(tag):
                    with state_lock:
                        active += 1
                        max_active = max(max_active, active)
                    time.sleep(0.025)
                    with state_lock:
                        active -= 1
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_gpu_worker, args=("rvc_worker",)),
        threading.Thread(target=_gpu_worker, args=("whisper_worker",)),
        threading.Thread(target=_gpu_worker, args=("ffmpeg_nvenc",)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors
    assert max_active == 1
    assert not gpu_lock.is_busy


def test_batch_runner_end_to_end_3_chapters_real_ffmpeg_dual_16x9_and_9x16(
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    ff, fp = resolve_ffmpeg_paths()
    if not (ff and fp):
        return

    db = BatchDatabase(tmp_path / "data" / "queue.db")
    store = ProjectStore()
    cache = CacheManager(tmp_path / "cache")
    secrets = SecretStore(backend=InMemorySecretBackend())
    gpu_lock = GpuLock()

    tpl_proj = Project(name="Batch E2E Template")
    tpl_proj.export_preset.codec = "libx264"
    tpl_proj.export_preset.preset = "ultrafast"
    tpl = BatchTemplate.from_project(
        tpl_proj,
        export_modes=["16:9", "9:16"],
        skip_rewrite=True,
    )
    tpl_path = tmp_path / "e2e.template.json"
    save_template(tpl, tpl_path)

    chapters = []
    for i in range(1, 4):
        ch_file = tmp_path / f"chuong_{i}.txt"
        ch_file.write_text(f"第{i}章 测试章节\n这是第{i}章的内容。", encoding="utf-8")
        chapters.append((i, f"Chương {i:02d}", ch_file))

    fake_gen = _CountingFakeGenerator()
    fake_tts = _CountingFakeTTSProvider(make_wav_bytes)

    runner = BatchRunner(
        db,
        projects_root=tmp_path / "projects",
        project_store=store,
        cache_manager=cache,
        secret_store=secrets,
        gpu_lock=gpu_lock,
        ffmpeg_path=ff,
        pipeline_factory=lambda: ScriptPipeline(fake_gen, cache=cache),
        tts_provider_factory=lambda _pid: fake_tts,
        apply_loudnorm=False,
    )

    try:
        job_id, _ = runner.enqueue_chapters(
            job_name="3-Chapter Dual Export",
            template_path=tpl_path,
            chapters=chapters,
        )
        summary = runner.run_job(job_id)
        assert summary.final_status == "COMPLETED"
        assert summary.done_count == 3
        assert len(summary.outputs) == 6  # 3 chapters x (16:9 + 9:16)
        for mp4 in summary.outputs:
            assert mp4.is_file()
            assert mp4.stat().st_size > 1500
            assert mp4.with_suffix(".srt").is_file()
    finally:
        db.close()
