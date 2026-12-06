"""Headless pytest-qt test for Tab 5 BatchWorkspace template save, folder import & async run."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pytestqt.qtbot import QtBot

from src.ai.gemini_client import GenerationResult
from src.ai.pipeline import ScriptPipeline
from src.app.container import AppContainer
from src.batch.runner import BatchRunner
from src.core.models import WordTiming
from src.core.secrets import InMemorySecretBackend, SecretStore
from src.tts.base import SynthesisRequest, SynthesisResult, VoiceInfo
from src.ui.main_window import MainWindow
from src.ui.widgets.batch_workspace import BatchWorkspace
from src.video.encoder import RenderResult, VideoEncoder
from src.video.filtergraph import RenderSpec


class _StubGen:
    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        if "từ điển" in prompt.lower() or "json" in prompt.lower():
            return GenerationResult(text="[]", model=model)
        return GenerationResult(
            text="Câu chuyện bắt đầu. [pause:0.4s] Mọi thứ đều yên tĩnh.", model=model
        )


class _StubTTS:
    id = "edge_tts"
    display_name = "Stub EdgeTTS"
    supports_word_timings = True
    requires_gpu = False

    def __init__(self, wav_factory: Callable[..., bytes]) -> None:
        self._wav_factory = wav_factory

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="vi-VN-NamMinhNeural", name="Nam Minh", locale="vi-VN")]

    def synthesize_segment(self, request: SynthesisRequest) -> SynthesisResult:
        return SynthesisResult(
            audio_bytes=self._wav_factory(duration_sec=0.4, sample_rate=48000),
            audio_format="wav",
            sample_rate=48000,
            duration_ms=400,
            word_timings=[WordTiming(word="test", start_ms=0, end_ms=400)],
        )


class _StubEncoder(VideoEncoder):
    def render(
        self,
        spec: RenderSpec,
        *,
        progress_cb: Callable | None = None,
        cancel_check: Callable[[], bool] | None = None,
        allow_cpu_fallback: bool = True,
    ) -> RenderResult:
        spec.output_path.parent.mkdir(parents=True, exist_ok=True)
        spec.output_path.write_bytes(b"STUB-MP4")
        return RenderResult(
            output_path=spec.output_path,
            duration_ms=400,
            elapsed_sec=0.01,
            codec_used="libx264",
            fell_back_to_cpu=False,
        )


def test_batch_workspace_template_enqueue_run_and_open_chapter(
    qtbot: QtBot,
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    secrets.set_gemini_keys(["AIzaSyUiBatchSecretKey12345678901234"])
    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=secrets,
        probe_hardware=False,
    )
    container.create_project("Bộ Truyện Mẫu", aspect_ratio="16:9")

    def _make_runner() -> BatchRunner:
        return BatchRunner(
            container.batch_db,
            projects_root=container.projects_root_path(),
            project_store=container.project_store,
            cache_manager=container.cache_manager,
            secret_store=container.secret_store,
            gpu_lock=container.gpu_lock,
            pipeline_factory=lambda: ScriptPipeline(_StubGen(), cache=container.cache_manager),
            tts_provider_factory=lambda _pid: _StubTTS(make_wav_bytes),
            encoder_factory=lambda: _StubEncoder(ffmpeg_path="stub", gpu_lock=container.gpu_lock),
            apply_loudnorm=False,
        )

    ws = BatchWorkspace(container, runner_factory=_make_runner)
    qtbot.addWidget(ws)

    # Save template from current project (dual 16:9 + 9:16 mode) and confirm zero API key leak.
    ws._export_mode_combo.setCurrentIndex(2)
    tpl_path = container.templates_root_path() / "series.json"
    ws.save_template_from_current_project(tpl_path)
    raw_tpl = tpl_path.read_text(encoding="utf-8")
    assert "AIzaSyUiBatchSecretKey" not in raw_tpl

    # Enqueue a folder of 2 chapters in natural order.
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    (chapters_dir / "chuong_10.txt").write_text("第10章 结局", encoding="utf-8")
    (chapters_dir / "chuong_2.txt").write_text("第2章 相遇", encoding="utf-8")

    job_id = ws.enqueue_folder(chapters_dir, job_name="Series Test")
    assert ws._table.rowCount() == 2
    assert ws._table.item(0, 1).text() == "chuong_2"
    assert ws._table.item(1, 1).text() == "chuong_10"

    # Run async batch job on QThreadPool and wait until finished.
    ws.start_or_resume_job()
    qtbot.waitUntil(lambda: not ws._running, timeout=15_000)

    assert ws._progress_bar.value() == 100
    assert ws._table.item(0, 3).text() == "DONE"
    assert ws._table.item(1, 3).text() == "DONE"

    items = container.batch_db.list_items(job_id)
    assert len(items) == 2
    assert all(it.stage == "RENDERED" for it in items)

    # Verify MainWindow wires Tab 5 and opens a chapter project into Editor (Tab 3).
    win = MainWindow(container)
    qtbot.addWidget(win)
    win.switch_workspace(4)
    assert win.current_workspace_index == 4
    win.open_project_path(items[0].project_dir)
    assert win.current_workspace_index == 2
    assert container.current_project is not None
    assert container.current_project.name == "chuong_2"
    container.shutdown()
