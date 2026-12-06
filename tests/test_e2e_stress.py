"""Pass 8 end-to-end stress tests: 15k-char CN chapter, 16:9 & 9:16 real FFmpeg, cache & launcher."""

from __future__ import annotations

import os
import struct
import time
import zlib
from collections.abc import Callable
from pathlib import Path

from pytestqt.qtbot import QtBot

from src.ai.gemini_client import GenerationResult
from src.ai.pipeline import ScriptPipeline
from src.app.container import AppContainer
from src.core.cache import CacheManager, cleanup_temp_previews
from src.core.config import resolve_ffmpeg_paths
from src.core.models import BgmClip, GlossaryEntry, OverlayItem, Segment, WordTiming
from src.core.secrets import InMemorySecretBackend, SecretStore
from src.subtitles.aligner import SubtitleAligner
from src.subtitles.formatter import export_project_subtitles
from src.tts.base import SynthesisRequest, SynthesisResult, VoiceInfo
from src.tts.engine import TTSEngine
from src.ui.widgets.export_workspace import ExportWorkspace
from src.ui.widgets.settings_dialog import SettingsDialog
from src.video.encoder import estimate_export_metrics
from src.video.filtergraph import RenderSpec
from src.video.prober import probe_media


def _write_rgba_png(path: Path, w: int = 96, h: int = 96) -> None:
    raw = b"".join(b"\x00" + (b"\x3b\x82\xf6\xcc" * w) for _ in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


class _StressFakeGenerator:
    """Fast deterministic generator simulating Gemini responses across large multi-chunk chapters."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        self.calls += 1
        if "JSON" in prompt or "từ điển" in prompt.lower():
            return GenerationResult(
                text='[{"source": "王林", "target": "Vương Lâm", "category": "character"}]',
                model=model,
                input_tokens=80,
                output_tokens=20,
            )
        if "trau chuốt" in system_instruction.lower() or "[pause:" in prompt:
            return GenerationResult(
                text=(
                    "Đêm khuya trên đỉnh núi Thanh Vân, gió lạnh thổi qua rừng trúc. [pause:0.4s] "
                    "Vương Lâm ngước nhìn bầu trời đầy sao, trong lòng dâng lên quyết tâm tu tiên."
                ),
                model=model,
                input_tokens=100,
                output_tokens=45,
            )
        return GenerationResult(
            text="Đêm khuya trên đỉnh núi Thanh Vân, Vương Lâm chậm rãi bước về phía sơn môn cổ kính.",
            model=model,
            input_tokens=100,
            output_tokens=40,
        )


class _StressFakeTTS:
    id = "edge_tts"
    display_name = "Stress Fake EdgeTTS"
    supports_word_timings = True
    requires_gpu = False

    def __init__(self, wav_factory: Callable[..., bytes]) -> None:
        self._wav_factory = wav_factory
        self.calls = 0

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="vi-VN-NamMinhNeural", name="Nam Minh", locale="vi-VN")]

    def synthesize_segment(self, request: SynthesisRequest) -> SynthesisResult:
        self.calls += 1
        words = request.text.split()
        dur_ms = 400
        n = max(1, len(words))
        timings = [
            WordTiming(
                word=w,
                start_ms=int(i * dur_ms / n),
                end_ms=max(int(i * dur_ms / n), int((i + 1) * dur_ms / n)),
            )
            for i, w in enumerate(words)
        ]
        return SynthesisResult(
            audio_bytes=self._wav_factory(duration_sec=0.4, sample_rate=48000),
            audio_format="wav",
            sample_rate=48000,
            duration_ms=dur_ms,
            word_timings=timings,
        )


def test_stress_15k_char_chinese_chapter_pipeline_and_cache_reuse(
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    """Stress test a 15,000+ Chinese char chapter end-to-end through AI, TTS, and SRT/ASS."""
    paragraph = (
        "夜深人静，青云山巅寒风呼啸，王林独立于悬崖之畔，望着远处隐约浮现的仙门古阵，眼中闪过一丝决绝之色。"
        "他紧握手中灵石，体内灵气缓缓流转，纵使前路漫漫、危机四伏，亦绝不轻言退缩。\n\n"
    )
    # Build >15,000 Chinese characters plus interspersed web-novel ads to verify cleaning + chunking.
    giant_cn = ("求收藏！求推荐！笔趣阁 www.biquge.com\n" + paragraph) * 195
    assert len(giant_cn) > 15_000

    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=SecretStore(backend=InMemorySecretBackend()),
        probe_hardware=False,
    )
    try:
        project, project_dir = container.create_project("Stress 15k CN Chapter", "16:9")
        gen = _StressFakeGenerator()
        pipeline = ScriptPipeline(gen, cache=container.cache_manager)
        glossary = [GlossaryEntry(source="王林", target="Vương Lâm", category="character")]

        result = pipeline.run_full_pipeline(giant_cn, project.ai_config, glossary)
        assert result.stats.api_calls >= 6  # multi-chunk translate + rewrite + polish
        assert len(result.segments) >= 2
        assert "笔趣阁" not in result.translated_text

        # Repeat exact pipeline -> 100% cache hit, zero extra API calls!
        calls_before = gen.calls
        result2 = pipeline.run_full_pipeline(giant_cn, project.ai_config, glossary)
        assert gen.calls == calls_before
        assert result2.stats.cache_hits > 0

        project.segments = result.segments[:6]
        tts_provider = _StressFakeTTS(make_wav_bytes)
        tts_engine = TTSEngine(container.cache_manager)
        tts_res = tts_engine.synthesize_project(
            project, project_dir, tts_provider, apply_loudnorm=False
        )
        assert tts_res.stitch.output_wav_path.is_file()
        assert tts_res.stitch.total_duration_ms > 1500

        # Align & export both 16:9 and 9:16 ASS/SRT without overlapping cues.
        aligner = SubtitleAligner(gpu_lock=container.gpu_lock)
        cues, src_label = aligner.generate_cues(project, project_dir)
        assert src_label == "word_timings"
        assert len(cues) >= 2
        for prev, curr in zip(cues, cues[1:], strict=False):
            assert prev.end_ms <= curr.start_ms

        for aspect in ("16:9", "9:16"):
            project.set_aspect_ratio(aspect)
            exp = export_project_subtitles(project, project_dir, cues)
            assert exp.srt_path.is_file()
            ass_text = exp.ass_path.read_text(encoding="utf-8")
            assert "Vương Lâm" in ass_text
            expected_res = "PlayResX: 1920" if aspect == "16:9" else "PlayResX: 1080"
            assert expected_res in ass_text
    finally:
        container.shutdown()


def test_e2e_real_ffmpeg_render_16x9_and_9x16_with_logo_bgm_and_vietnamese_ass(
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    """Full real-FFmpeg production verification for both 16:9 YouTube and 9:16 TikTok outputs."""
    ff, fp = resolve_ffmpeg_paths()
    if not (ff and fp):
        return

    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=SecretStore(backend=InMemorySecretBackend()),
        probe_hardware=True,
    )
    try:
        project, project_dir = container.create_project("E2E Dual Aspect Audit", "16:9")

        # Synthesize short Vietnamese narration + BGM + PNG watermark + ASS subtitles.
        project.segments = [
            Segment(order=0, text="Đêm khuya trên núi Thanh Vân, Vương Lâm bước tới.", pause_after_ms=300),
            Segment(order=1, text="Hành trình tu tiên chính thức bắt đầu từ hôm nay.", pause_after_ms=300),
        ]
        tts_engine = TTSEngine(container.cache_manager, ffmpeg_path=ff)
        tts_engine.synthesize_project(
            project, project_dir, _StressFakeTTS(make_wav_bytes), apply_loudnorm=False
        )

        logo_path = project_dir / "assets" / "logo.png"
        _write_rgba_png(logo_path)
        bgm_path = project_dir / "assets" / "bgm.wav"
        bgm_path.write_bytes(make_wav_bytes(duration_sec=1.5, sample_rate=48000))

        project.timeline.overlays.append(
            OverlayItem(kind="image", source_path="assets/logo.png", x=0.82, y=0.05, w=0.13, h=0.13, opacity=0.75)
        )
        project.timeline.bgm_clips.append(
            BgmClip(source_path="assets/bgm.wav", volume=0.18, auto_ducking=True, loop_to_fill=True)
        )

        aligner = SubtitleAligner(gpu_lock=container.gpu_lock)
        cues, _ = aligner.generate_cues(project, project_dir)

        encoder = container.create_video_encoder()
        for aspect, exp_w, exp_h in (("16:9", 1920, 1080), ("9:16", 1080, 1920)):
            project.set_aspect_ratio(aspect)
            export_project_subtitles(project, project_dir, cues)
            out_mp4 = project_dir / "exports" / f"final_{aspect.replace(':', 'x')}.mp4"
            spec = RenderSpec.from_project(project, project_dir, output_path=out_mp4)
            res = encoder.render(spec, allow_cpu_fallback=True)
            assert res.output_path.is_file()
            assert res.output_path.stat().st_size > 2500

            info = probe_media(res.output_path, ffprobe_path=fp)
            assert info.width == exp_w
            assert info.height == exp_h
            assert info.has_video and info.has_audio
            assert info.duration_ms >= 800

        assert not container.gpu_lock.is_busy
    finally:
        container.shutdown()


def test_cache_pruning_temp_cleanup_export_estimate_and_run_bat(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    cache = CacheManager(tmp_path / "cache")
    old_file = cache.put_bytes("tts", "old_key", b"A" * 4096, suffix=".wav")
    new_file = cache.put_bytes("ai", "new_key", b"B" * 2048, suffix=".json")

    # Backdate old_file by 20 days.
    past = time.time() - 20 * 86400
    os.utime(old_file, (past, past))

    removed, freed = cache.prune_older_than(14.0)
    assert removed == 1
    assert freed == 4096
    assert not old_file.exists()
    assert new_file.is_file()

    # Temp preview cleanup removes preview_clip*.mp4 & *.tmp without touching final exports!
    proj_exports = tmp_path / "projects" / "demo" / "exports"
    proj_exports.mkdir(parents=True)
    preview_mp4 = proj_exports / "preview_clip.mp4"
    final_mp4 = proj_exports / "final_ch01_16x9.mp4"
    preview_mp4.write_bytes(b"X" * 1024)
    final_mp4.write_bytes(b"Y" * 2048)

    rem_tmp, freed_tmp = cleanup_temp_previews(tmp_path / "projects")
    assert rem_tmp == 1
    assert freed_tmp == 1024
    assert not preview_mp4.exists()
    assert final_mp4.is_file()

    # Export estimator reflects duration, codec, and NVENC speed difference accurately.
    est_nvenc = estimate_export_metrics(
        duration_ms=600_000,
        width=1920,
        height=1080,
        fps=30,
        codec="h264_nvenc",
        cq_or_crf=20,
        has_nvenc=True,
    )
    est_cpu = estimate_export_metrics(
        duration_ms=600_000,
        width=1920,
        height=1080,
        fps=30,
        codec="libx264",
        cq_or_crf=20,
        has_nvenc=False,
    )
    assert est_nvenc.estimated_size_mb > 100.0
    assert est_nvenc.estimated_render_sec < est_cpu.estimated_render_sec
    assert "MB" in est_nvenc.summary_text

    # UI integration: SettingsDialog cache cleanup + ExportWorkspace live estimate label.
    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=SecretStore(backend=InMemorySecretBackend()),
        probe_hardware=False,
    )
    try:
        container.create_project("Estimate UI Test", "16:9")
        exp_ws = ExportWorkspace(container)
        qtbot.addWidget(exp_ws)
        assert "Ước lượng:" in exp_ws._estimate_label.text()
        assert "MB" in exp_ws._estimate_label.text()

        dlg = SettingsDialog(container)
        qtbot.addWidget(dlg)
        assert "Cache tổng:" in dlg._cache_stats_label.text()
        dlg._on_cleanup_temp_previews()
        assert "Đã dọn" in dlg._cache_stats_label.text()
    finally:
        container.shutdown()

    # Verify Windows 1-click launcher exists and invokes uv + src.app.main.
    launcher = Path(__file__).resolve().parents[1] / "run.bat"
    assert launcher.is_file()
    bat_text = launcher.read_text(encoding="utf-8")
    assert "src.app.main" in bat_text
    assert "uv.exe" in bat_text
