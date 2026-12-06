"""Golden and parametrized tests for Vietnamese SRT/ASS subtitle sync, wrapping, and Whisper alignment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.core.gpu_lock import GpuLock
from src.core.models import Project, Resolution, SubtitleConfig, WordTiming
from src.subtitles.aligner import (
    SubtitleAligner,
    SubtitleError,
    build_cues_from_segments,
    build_cues_from_word_timings,
)
from src.subtitles.formatter import (
    export_project_subtitles,
    format_ass,
    format_ass_timestamp,
    format_srt,
    format_srt_timestamp,
    hex_to_ass_color,
    resolve_vietnamese_font,
    wrap_subtitle_lines,
)
from src.subtitles.models import NarrationSegmentSpan
from src.tts.worker_client import WorkerManager

_WHISPER_STUB = """
import json, sys
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    rid, cmd = req["id"], req["cmd"]
    if cmd == "ping":
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"worker": "whisper", "device": "cuda", "backends": ["faster_whisper"]}}), flush=True)
    elif cmd == "transcribe":
        print(json.dumps({
            "v": 1, "id": rid, "ok": True,
            "result": {
                "words": [
                    {"word": "Đêm", "start_ms": 100, "end_ms": 300},
                    {"word": "khuya", "start_ms": 320, "end_ms": 600},
                    {"word": "thanh", "start_ms": 620, "end_ms": 880},
                    {"word": "vắng.", "start_ms": 900, "end_ms": 1200},
                    {"word": "Gió", "start_ms": 2000, "end_ms": 2250},
                    {"word": "lạnh", "start_ms": 2270, "end_ms": 2600}
                ],
                "segments": [],
                "inference_ms": 42,
                "device": "cuda"
            }
        }), flush=True)
    elif cmd == "shutdown":
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"bye": True}}), flush=True)
        sys.exit(0)
"""


@pytest.mark.parametrize(
    ("ms", "srt_expected", "ass_expected"),
    [
        pytest.param(0, "00:00:00,000", "0:00:00.00", id="zero"),
        pytest.param(1250, "00:00:01,250", "0:00:01.25", id="one_point_25s"),
        pytest.param(3_723_456, "01:02:03,456", "1:02:03.46", id="over_one_hour"),
    ],
)
def test_timestamp_formatters(ms: int, srt_expected: str, ass_expected: str) -> None:
    assert format_srt_timestamp(ms) == srt_expected
    assert format_ass_timestamp(ms) == ass_expected


@pytest.mark.parametrize(
    ("hex_rgb", "opacity", "expected_ass"),
    [
        pytest.param("#FFFFFF", 1.0, "&H00FFFFFF", id="opaque_white"),
        pytest.param("#FF0000", 1.0, "&H000000FF", id="opaque_red_bgr_order"),
        pytest.param("#000000", 0.5, "&H80000000", id="half_transparent_black"),
        pytest.param("#FACC15", 1.0, "&H0015CCFA", id="opaque_gold_bgr"),
        pytest.param("#00FF00", 0.0, "&HFF00FF00", id="fully_transparent_green"),
    ],
)
def test_hex_to_ass_color_uses_bgr_and_inverted_alpha(
    hex_rgb: str, opacity: float, expected_ass: str
) -> None:
    assert hex_to_ass_color(hex_rgb, opacity=opacity) == expected_ass


def test_word_timing_chunker_splits_on_dramatic_pauses_and_never_overlaps() -> None:
    words = [
        WordTiming(word="Đêm", start_ms=0, end_ms=250),
        WordTiming(word="khuya", start_ms=260, end_ms=520),
        WordTiming(word="thanh", start_ms=530, end_ms=780),
        WordTiming(word="vắng.", start_ms=790, end_ms=1100),
        # 900ms dramatic pause -> MUST split into a separate cue!
        WordTiming(word="Gió", start_ms=2000, end_ms=2250),
        WordTiming(word="lạnh", start_ms=2260, end_ms=2550),
        WordTiming(word="thổi", start_ms=2560, end_ms=2850),
        WordTiming(word="qua.", start_ms=2860, end_ms=3200),
    ]
    cues = build_cues_from_word_timings(words, max_chars_per_line=42, pause_break_ms=550)
    assert len(cues) == 2
    assert cues[0].text == "Đêm khuya thanh vắng."
    assert cues[0].start_ms == 0 and cues[0].end_ms == 1100
    assert cues[1].text == "Gió lạnh thổi qua."
    assert cues[1].start_ms == 2000 and cues[1].end_ms == 3200
    assert cues[0].end_ms <= cues[1].start_ms


def test_segment_fallback_proportionally_splits_long_vietnamese_paragraph() -> None:
    text = (
        "Đêm khuya thanh vắng, tiếng sáo trúc ngân vang giữa rừng trúc xanh thẳm, "
        "khiến lòng Vương Lâm bỗng dâng lên nỗi nhớ cố hương da diết khôn nguôi."
    )
    spans = [
        NarrationSegmentSpan(segment_id="s1", order=0, text=text, start_ms=500, end_ms=6500)
    ]
    # 9:16 narrow layout (24 chars/line * 2 = 48 chars/cue)
    cues = build_cues_from_segments(spans, max_chars_per_line=24, max_lines=2)
    assert len(cues) >= 3
    assert cues[0].start_ms == 500
    assert cues[-1].end_ms == 6500
    for prev, nxt in zip(cues, cues[1:], strict=False):
        assert prev.end_ms <= nxt.start_ms
        assert prev.end_ms > prev.start_ms


def test_golden_vietnamese_srt_and_ass_for_16x9_and_9x16_and_karaoke(tmp_path: Path) -> None:
    diacritics_line = "Ăn quả nhớ kẻ trồng cây — ă â đ ê ô ơ ư ắ ằ ẳ ẵ ặ ệ ợ ử."
    words = [
        WordTiming(word="Ăn", start_ms=100, end_ms=300),
        WordTiming(word="quả", start_ms=310, end_ms=600),
        WordTiming(word="nhớ", start_ms=610, end_ms=900),
        WordTiming(word="kẻ", start_ms=910, end_ms=1150),
        WordTiming(word="trồng", start_ms=1160, end_ms=1450),
        WordTiming(word="cây.", start_ms=1460, end_ms=1800),
    ]
    cues = build_cues_from_word_timings(words, max_chars_per_line=42)
    srt_text = format_srt(cues, max_chars_per_line=42)
    assert "00:00:00,100 --> 00:00:01,800" in srt_text
    assert "Ăn quả nhớ kẻ trồng cây." in srt_text

    # Balanced wrapping keeps Vietnamese words intact.
    wrapped = wrap_subtitle_lines(diacritics_line, max_chars_per_line=32, max_lines=2)
    assert len(wrapped) == 2
    assert " ".join(wrapped) == diacritics_line

    # 16:9 ASS golden assertions (box style + karaoke tags)
    cfg = SubtitleConfig(
        font_family="Roboto",
        font_size_ratio=0.05,
        primary_color="#FFFFFF",
        outline_color="#000000",
        bg_box_opacity=0.5,
        position_y_ratio=0.85,
        highlight_active_word=True,
        highlight_color="#FACC15",
    )
    ass_16x9 = format_ass(cues, cfg, Resolution.for_aspect_ratio("16:9"), resolved_font="Roboto")
    assert "PlayResX: 1920" in ass_16x9
    assert "PlayResY: 1080" in ass_16x9
    assert "Style: Default,Roboto,54,&H0015CCFA,&H00FFFFFF,&H00000000,&H80000000" in ass_16x9
    assert r"{\kf20}Ăn" in ass_16x9
    assert "Dialogue: 0,0:00:00.10,0:00:01.80,Default,,0,0,0,," in ass_16x9

    # 9:16 ASS golden assertions (no box -> BorderStyle=1)
    cfg_9x16 = cfg.model_copy(update={"bg_box_opacity": 0.0, "highlight_active_word": False})
    ass_9x16 = format_ass(cues, cfg_9x16, Resolution.for_aspect_ratio("9:16"), resolved_font="Arial")
    assert "PlayResX: 1080" in ass_9x16
    assert "PlayResY: 1920" in ass_9x16
    assert ",1,3,2,2," in ass_9x16

    # Font fallback when requested font is absent from synthetic font directory.
    fake_fonts = tmp_path / "fonts"
    fake_fonts.mkdir()
    (fake_fonts / "arial.ttf").write_bytes(b"")
    resolved, used_fallback = resolve_vietnamese_font("NonExistentFont", font_dirs=(fake_fonts,))
    assert resolved == "Arial"
    assert used_fallback is True


def test_subtitle_aligner_auto_timings_whisper_worker_and_export(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    work_dir = project_dir / "work"
    work_dir.mkdir(parents=True)
    project = Project(name="Sub Sync Test")

    # Missing timings raises clear SubtitleError.
    aligner = SubtitleAligner()
    with pytest.raises(SubtitleError, match="narration_timings.json"):
        aligner.generate_cues(project, project_dir)

    # Write narration_timings.json with segment spans -> Tier 1B aligns cleanly.
    (work_dir / "narration_timings.json").write_text(
        json.dumps(
            {
                "total_duration_ms": 3000,
                "sample_rate": 48000,
                "segments": [
                    {
                        "segment_id": "s1",
                        "order": 0,
                        "text": "Vương Lâm lặng lẽ nhìn bầu trời đêm.",
                        "start_ms": 0,
                        "end_ms": 2800,
                    }
                ],
                "words": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cues, src = aligner.generate_cues(project, project_dir)
    assert src == "segment_timings"
    assert len(cues) == 1

    exported = export_project_subtitles(project, project_dir, cues, source_used=src)
    assert exported.srt_path.is_file()
    assert exported.ass_path.is_file()
    assert "Vương Lâm lặng lẽ nhìn bầu trời đêm." in exported.ass_path.read_text(encoding="utf-8")

    # Tier 2 faster-whisper via stub worker subprocess + GpuLock.
    stub = tmp_path / "whisper_stub.py"
    stub.write_text(_WHISPER_STUB, encoding="utf-8")
    (work_dir / "narration.wav").write_bytes(b"RIFFFAKE")
    workers = WorkerManager(tmp_path, command_overrides={"whisper": [sys.executable, str(stub)]})
    try:
        project.subtitle_config.source = "faster_whisper"
        w_aligner = SubtitleAligner(worker_manager=workers, gpu_lock=GpuLock())
        w_cues, w_src = w_aligner.generate_cues(project, project_dir)
        assert w_src == "faster_whisper"
        assert len(w_cues) == 2
        assert w_cues[0].text == "Đêm khuya thanh vắng."
        assert w_cues[1].text == "Gió lạnh"
    finally:
        workers.shutdown_all()

