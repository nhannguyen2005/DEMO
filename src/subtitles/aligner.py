"""Two-tier subtitle aligner: native TTS timings (0 VRAM) + optional faster-whisper worker."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from src.core.gpu_lock import GpuLock
from src.core.models import Project, SubtitleConfig, SubtitleCue, WordTiming
from src.subtitles.models import NarrationSegmentSpan, NarrationTimings
from src.tts.worker_client import WorkerManager

logger = logging.getLogger("audio_story_studio.subtitles.aligner")

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?…;:,])\s+")
_SENTENCE_END_CHARS = frozenset({".", "!", "?", "…", ";"})


class SubtitleError(RuntimeError):
    """Raised when subtitle alignment or export cannot proceed."""


def build_cues_from_word_timings(
    words: list[WordTiming],
    *,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    pause_break_ms: int = 550,
    max_cue_duration_ms: int = 6000,
) -> list[SubtitleCue]:
    """Group WordTiming items into readable, non-overlapping Vietnamese subtitle cues."""
    valid_words = [w for w in words if w.word.strip()]
    if not valid_words:
        return []

    max_chars = max(16, max_chars_per_line * max(1, max_lines))
    ordered = sorted(valid_words, key=lambda w: (w.start_ms, w.end_ms))

    cues: list[SubtitleCue] = []
    bucket: list[WordTiming] = []
    bucket_len = 0

    def _flush() -> None:
        nonlocal bucket, bucket_len
        if not bucket:
            return
        text = " ".join(w.word.strip() for w in bucket).strip()
        start_ms = bucket[0].start_ms
        end_ms = max(start_ms + 120, bucket[-1].end_ms)
        if cues and start_ms < cues[-1].end_ms:
            start_ms = cues[-1].end_ms
            end_ms = max(start_ms + 80, end_ms)
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
                words=list(bucket),
            )
        )
        bucket = []
        bucket_len = 0

    for word in ordered:
        token = word.word.strip()
        if bucket:
            gap_ms = word.start_ms - bucket[-1].end_ms
            span_ms = word.end_ms - bucket[0].start_ms
            projected_len = bucket_len + 1 + len(token)
            prev_ended_sentence = bucket[-1].word.strip()[-1:] in _SENTENCE_END_CHARS
            if (
                gap_ms >= pause_break_ms
                or projected_len > max_chars
                or span_ms > max_cue_duration_ms
                or (prev_ended_sentence and bucket_len >= max_chars_per_line // 2)
            ):
                _flush()

        bucket.append(word)
        bucket_len = bucket_len + (1 if bucket_len else 0) + len(token)

    _flush()
    return _enforce_non_overlapping(cues)


def _split_text_for_cues(text: str, max_chars: int) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]
    chunks: list[str] = []
    current = ""

    def _emit_long_clause(clause: str) -> None:
        words = clause.split()
        buf = ""
        for w in words:
            candidate = f"{buf} {w}".strip() if buf else w
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = w
        if buf:
            chunks.append(buf)

    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            _emit_long_clause(clause)
            continue
        candidate = f"{current} {clause}".strip() if current else clause
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = clause

    if current:
        chunks.append(current)
    return chunks


def build_cues_from_segments(
    segments: list[NarrationSegmentSpan],
    *,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
) -> list[SubtitleCue]:
    """Proportionally split segment spans into readable cues when word timings are absent."""
    if not segments:
        return []

    max_chars = max(16, max_chars_per_line * max(1, max_lines))
    cues: list[SubtitleCue] = []

    for seg in sorted(segments, key=lambda s: (s.start_ms, s.order)):
        parts = _split_text_for_cues(seg.text, max_chars)
        if not parts:
            continue
        seg_dur = max(100, seg.end_ms - seg.start_ms)
        weights = [max(1, len(re.sub(r"\s+", "", p))) for p in parts]
        total_weight = sum(weights)

        cursor = seg.start_ms
        for idx, (part, weight) in enumerate(zip(parts, weights, strict=False)):
            if idx == len(parts) - 1:
                end_ms = max(cursor + 80, seg.end_ms)
            else:
                alloc = max(120, int(round(seg_dur * (weight / total_weight))))
                end_ms = min(seg.end_ms, cursor + alloc)
                end_ms = max(cursor + 80, end_ms)

            # Generate proportional word timings inside each cue so karaoke mode still works.
            cue_words = _estimate_words_in_span(part, cursor, end_ms)
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_ms=cursor,
                    end_ms=end_ms,
                    text=part,
                    words=cue_words,
                )
            )
            cursor = end_ms

    return _enforce_non_overlapping(cues)


def _estimate_words_in_span(text: str, start_ms: int, end_ms: int) -> list[WordTiming]:
    tokens = [tok for tok in text.split() if tok]
    if not tokens:
        return []
    dur = max(len(tokens), end_ms - start_ms)
    weights = [max(1, len(tok)) for tok in tokens]
    total = sum(weights)
    out: list[WordTiming] = []
    cur = start_ms
    for idx, (tok, w) in enumerate(zip(tokens, weights, strict=False)):
        nxt = end_ms if idx == len(tokens) - 1 else min(end_ms, cur + max(1, int(round(dur * w / total))))
        nxt = max(cur, nxt)
        out.append(WordTiming(word=tok, start_ms=cur, end_ms=nxt))
        cur = nxt
    return out


def _enforce_non_overlapping(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Guarantee strictly non-overlapping, re-indexed cues (1..N)."""
    cleaned: list[SubtitleCue] = []
    for cue in sorted(cues, key=lambda c: (c.start_ms, c.end_ms)):
        start_ms = cue.start_ms
        end_ms = max(start_ms + 50, cue.end_ms)
        if cleaned and start_ms < cleaned[-1].end_ms:
            # Trim previous cue end slightly so adjacent cues never overlap in libass.
            prev = cleaned[-1]
            if start_ms > prev.start_ms + 50:
                cleaned[-1] = prev.model_copy(update={"end_ms": start_ms})
            else:
                start_ms = prev.end_ms
                end_ms = max(start_ms + 50, end_ms)
        cleaned.append(
            cue.model_copy(
                update={"index": len(cleaned) + 1, "start_ms": start_ms, "end_ms": end_ms}
            )
        )
    return cleaned


class SubtitleAligner:
    """Builds synchronized SubtitleCue lists from TTS timings or optional faster-whisper."""

    def __init__(
        self,
        *,
        worker_manager: WorkerManager | None = None,
        gpu_lock: GpuLock | None = None,
    ) -> None:
        self._workers = worker_manager
        self._gpu_lock = gpu_lock or GpuLock()

    def generate_cues(
        self,
        project: Project,
        project_dir: Path,
        *,
        whisper_model_size: str = "small",
    ) -> tuple[list[SubtitleCue], str]:
        """Generate cues according to project.subtitle_config.source.

        Returns (cues, source_used_label).
        """
        cfg: SubtitleConfig = project.subtitle_config
        work_dir = project_dir / "work"
        timings_path = work_dir / "narration_timings.json"
        narration_wav = work_dir / "narration.wav"

        if cfg.source == "manual":
            if not cfg.cues:
                raise SubtitleError("Chế độ phụ đề thủ công chưa có dòng phụ đề nào.")
            return _enforce_non_overlapping(cfg.cues), "manual"

        if cfg.source == "faster_whisper":
            return self._align_via_whisper(narration_wav, cfg, whisper_model_size), "faster_whisper"

        # Default "auto_timing": prefer native WordBoundary -> Segment spans -> faster-whisper fallback.
        if timings_path.is_file():
            timings = NarrationTimings.from_json_file(timings_path)
            if timings.words:
                cues = build_cues_from_word_timings(
                    timings.words,
                    max_chars_per_line=cfg.max_chars_per_line,
                    max_lines=cfg.max_lines,
                )
                return cues, "word_timings"
            if timings.segments:
                cues = build_cues_from_segments(
                    timings.segments,
                    max_chars_per_line=cfg.max_chars_per_line,
                    max_lines=cfg.max_lines,
                )
                return cues, "segment_timings"

        # Imported external audio without segment timings -> try faster-whisper if worker available.
        if narration_wav.is_file() and self._workers is not None:
            return self._align_via_whisper(narration_wav, cfg, whisper_model_size), "faster_whisper"

        raise SubtitleError(
            "Chưa tìm thấy dữ liệu timing audio (work/narration_timings.json). "
            "Hãy tổng hợp giọng đọc ở Tab 2 trước hoặc bật nguồn 'faster-whisper' cho audio import."
        )

    def _align_via_whisper(
        self,
        narration_wav: Path,
        cfg: SubtitleConfig,
        model_size: str,
    ) -> list[SubtitleCue]:
        if not narration_wav.is_file():
            raise SubtitleError(f"Không tìm thấy file audio giọng đọc để căn phụ đề: {narration_wav}")
        if self._workers is None:
            raise SubtitleError("Chưa cấu hình WorkerManager cho faster-whisper.")

        with self._gpu_lock.lease("faster_whisper"):
            result = self._workers.request(
                "whisper",
                "transcribe",
                {
                    "audio_wav": str(narration_wav),
                    "language": "vi",
                    "model_size": model_size,
                    "word_timestamps": True,
                },
                timeout_sec=300.0,
            )

        logger.info(
            "faster-whisper aligned %s (%d words in %sms, peak_vram=%s MiB, device=%s)",
            narration_wav.name,
            len(result.get("words") or []),
            result.get("inference_ms", "?"),
            result.get("peak_vram_mib", "?"),
            result.get("device", "?"),
        )

        raw_words = result.get("words") or []
        if raw_words:
            words = [WordTiming.model_validate(w) for w in raw_words]
            return build_cues_from_word_timings(
                words,
                max_chars_per_line=cfg.max_chars_per_line,
                max_lines=cfg.max_lines,
            )

        raw_segments = result.get("segments") or []
        spans = [
            NarrationSegmentSpan(
                segment_id=f"w_{i}",
                order=i,
                text=str(seg.get("text", "")).strip(),
                start_ms=int(seg.get("start_ms", 0)),
                end_ms=int(seg.get("end_ms", 0)),
            )
            for i, seg in enumerate(raw_segments)
            if str(seg.get("text", "")).strip()
        ]
        if not spans:
            raise SubtitleError("faster-whisper không nhận diện được lời thoại nào trong audio.")
        return build_cues_from_segments(
            spans,
            max_chars_per_line=cfg.max_chars_per_line,
            max_lines=cfg.max_lines,
        )

