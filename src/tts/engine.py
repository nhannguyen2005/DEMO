"""Content-addressed cached TTS segment synthesizer and chapter narrator."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.cache import CacheManager, compute_tts_segment_key
from src.core.models import Project, Segment, TTSConfig, WordTiming
from src.tts.base import SynthesisRequest, TTSCancelledError, TTSError, TTSProvider
from src.tts.stitcher import (
    StitchResult,
    measure_wav_duration_ms,
    normalize_audio_to_wav,
    stitch_segments,
)

logger = logging.getLogger("audio_story_studio.tts.engine")


@dataclass(frozen=True)
class TTSProgress:
    """Progress snapshot emitted per segment during synthesis and stitching."""

    current: int
    total: int
    segment_id: str
    cache_hit: bool
    message: str


@dataclass
class SegmentSynthesisOutput:
    """Resolved on-disk WAV and timing metadata for one synthesized segment."""

    segment_id: str
    cache_key: str
    wav_path: Path
    duration_ms: int
    cache_hit: bool
    word_timings: list[WordTiming] = field(default_factory=list)


@dataclass
class ChapterSynthesisResult:
    """Full chapter synthesis + stitching result with cache telemetry."""

    stitch: StitchResult
    cache_hits: int
    synthesized_count: int
    segment_outputs: dict[str, SegmentSynthesisOutput] = field(default_factory=dict)


ProgressCallback = Callable[[TTSProgress], None]
CancelCheck = Callable[[], bool]


def _effective_voice_id(segment: Segment, tts_config: TTSConfig) -> str:
    if segment.voice_override:
        return segment.voice_override
    if tts_config.provider in {"edge_tts", "local_rvc"}:
        return tts_config.base_voice_id or "vi-VN-NamMinhNeural"
    return tts_config.api_voice_id or tts_config.base_voice_id


def _model_fingerprint(tts_config: TTSConfig) -> str:
    """Include local clone file mtime+size or provider-specific params in cache key."""
    parts: list[str] = [tts_config.clone_mode]
    for path_str in (
        tts_config.reference_audio_path,
        tts_config.rvc_model_path,
        tts_config.rvc_index_path,
        tts_config.imported_audio_path,
    ):
        if path_str:
            p = Path(path_str)
            if p.is_file():
                stat = p.stat()
                parts.append(f"{p.name}:{stat.st_size}:{stat.st_mtime_ns}")
            else:
                parts.append(path_str)
    if tts_config.provider == "local_rvc":
        parts.append(
            f"pitch={tts_config.rvc_pitch_shift}|idx={tts_config.rvc_index_rate}|prot={tts_config.rvc_protect}"
        )
    elif tts_config.provider == "local_zeroshot":
        parts.append(f"zs={tts_config.zeroshot_backend}")
    return "|".join(parts)


class TTSEngine:
    """Coordinates content-addressed segment caching, provider calls, and chapter stitching."""

    def __init__(
        self,
        cache: CacheManager,
        *,
        ffmpeg_path: str | None = None,
    ) -> None:
        self._cache = cache
        self._ffmpeg_path = ffmpeg_path

    def compute_segment_key(self, segment: Segment, tts_config: TTSConfig) -> str:
        voice_id = _effective_voice_id(segment, tts_config)
        rate = segment.rate_percent if segment.rate_percent != 0 else tts_config.rate_percent
        pitch = (
            segment.pitch_semitones
            if segment.pitch_semitones != 0.0
            else tts_config.pitch_semitones
        )
        return compute_tts_segment_key(
            text=segment.text,
            provider=tts_config.provider,
            voice_id=voice_id,
            rate_percent=rate,
            pitch_semitones=pitch,
            model_hash=_model_fingerprint(tts_config),
            sample_rate=tts_config.sample_rate,
        )

    def get_cached_segment(
        self, segment: Segment, tts_config: TTSConfig
    ) -> SegmentSynthesisOutput | None:
        key = self.compute_segment_key(segment, tts_config)
        wav_path = self._cache.get_path("tts", key, suffix=".wav")
        if wav_path is None:
            return None
        meta = self._cache.get_json("tts", f"{key}_meta") or {}
        duration_ms = int(meta.get("duration_ms") or measure_wav_duration_ms(wav_path))
        words = [WordTiming.model_validate(w) for w in meta.get("word_timings", [])]
        return SegmentSynthesisOutput(
            segment_id=segment.id,
            cache_key=key,
            wav_path=wav_path,
            duration_ms=duration_ms,
            cache_hit=True,
            word_timings=words,
        )

    def synthesize_segment(
        self,
        segment: Segment,
        tts_config: TTSConfig,
        provider: TTSProvider,
        *,
        force_regenerate: bool = False,
        style_instruction: str = "",
    ) -> SegmentSynthesisOutput:
        text = segment.text.strip()
        if not text:
            raise TTSError(f"Đoạn #{segment.order + 1} đang trống nội dung thoại.")

        if not force_regenerate:
            cached = self.get_cached_segment(segment, tts_config)
            if cached is not None:
                segment.cache_key = cached.cache_key
                segment.audio_path = str(cached.wav_path)
                segment.duration_ms = cached.duration_ms
                return cached

        key = self.compute_segment_key(segment, tts_config)
        voice_id = _effective_voice_id(segment, tts_config)
        rate = segment.rate_percent if segment.rate_percent != 0 else tts_config.rate_percent
        pitch = (
            segment.pitch_semitones
            if segment.pitch_semitones != 0.0
            else tts_config.pitch_semitones
        )

        extra: dict[str, Any] = {
            "reference_audio_path": tts_config.reference_audio_path,
            "rvc_model_path": tts_config.rvc_model_path,
            "rvc_index_path": tts_config.rvc_index_path,
            "rvc_pitch_shift": tts_config.rvc_pitch_shift,
            "rvc_index_rate": tts_config.rvc_index_rate,
            "rvc_protect": tts_config.rvc_protect,
            "zeroshot_backend": tts_config.zeroshot_backend,
            "imported_audio_path": tts_config.imported_audio_path,
        }
        req = SynthesisRequest(
            text=text,
            voice_id=voice_id,
            rate_percent=rate,
            pitch_semitones=pitch,
            sample_rate=tts_config.sample_rate,
            style_instruction=style_instruction,
            extra=extra,
        )
        res = provider.synthesize_segment(req)

        target_wav = self._cache.root_dir / "tts" / f"{key}.wav"
        duration_ms = normalize_audio_to_wav(
            res.audio_bytes,
            res.audio_format,
            target_wav,
            target_sample_rate=tts_config.sample_rate,
            ffmpeg_path=self._ffmpeg_path,
        )

        meta_payload = {
            "duration_ms": duration_ms,
            "provider": tts_config.provider,
            "voice_id": voice_id,
            "word_timings": [wt.model_dump() for wt in res.word_timings],
        }
        self._cache.put_json("tts", f"{key}_meta", meta_payload)

        segment.cache_key = key
        segment.audio_path = str(target_wav)
        segment.duration_ms = duration_ms

        return SegmentSynthesisOutput(
            segment_id=segment.id,
            cache_key=key,
            wav_path=target_wav,
            duration_ms=duration_ms,
            cache_hit=False,
            word_timings=list(res.word_timings),
        )

    def synthesize_project(
        self,
        project: Project,
        project_dir: Path,
        provider: TTSProvider,
        *,
        force_regenerate: bool = False,
        apply_loudnorm: bool = True,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> ChapterSynthesisResult:
        work_dir = project_dir / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        narration_wav = work_dir / "narration.wav"

        # Special direct-import path: user brings an external pre-recorded narration file.
        if project.tts_config.provider == "local_import":
            return self._import_external_narration(
                project, narration_wav, provider, apply_loudnorm=apply_loudnorm
            )

        if not project.segments:
            raise TTSError(
                "Chưa có đoạn thoại nào (Segments). Hãy tách nhịp ở Tab 1 (Kịch bản AI) trước."
            )

        ordered = sorted(project.segments, key=lambda s: s.order)
        wav_paths: dict[str, Path] = {}
        word_map: dict[str, list[WordTiming]] = {}
        outputs: dict[str, SegmentSynthesisOutput] = {}
        cache_hits = 0
        synthesized_count = 0

        for idx, seg in enumerate(ordered, start=1):
            if cancel_check and cancel_check():
                raise TTSCancelledError("Đã hủy tổng hợp giọng đọc theo yêu cầu người dùng.")

            out = self.synthesize_segment(
                seg,
                project.tts_config,
                provider,
                force_regenerate=force_regenerate,
                style_instruction=project.ai_config.storytelling_style,
            )
            outputs[seg.id] = out
            wav_paths[seg.id] = out.wav_path
            word_map[seg.id] = out.word_timings
            if out.cache_hit:
                cache_hits += 1
            else:
                synthesized_count += 1

            if progress_cb:
                tag = "Cache" if out.cache_hit else provider.display_name
                progress_cb(
                    TTSProgress(
                        current=idx,
                        total=len(ordered),
                        segment_id=seg.id,
                        cache_hit=out.cache_hit,
                        message=f"Đoạn {idx}/{len(ordered)} ({tag} · {out.duration_ms / 1000:.1f}s)",
                    )
                )

        if cancel_check and cancel_check():
            raise TTSCancelledError("Đã hủy trước bước ghép audio.")

        if progress_cb:
            progress_cb(
                TTSProgress(
                    current=len(ordered),
                    total=len(ordered),
                    segment_id="",
                    cache_hit=False,
                    message="Đang ghép nhịp và chuẩn hóa âm lượng (-14 LUFS)...",
                )
            )

        stitch = stitch_segments(
            ordered,
            wav_paths,
            word_map,
            narration_wav,
            sample_rate=project.tts_config.sample_rate,
            target_lufs=project.tts_config.target_lufs,
            ffmpeg_path=self._ffmpeg_path,
            apply_loudnorm=apply_loudnorm,
        )
        project.timeline.duration_ms = stitch.total_duration_ms
        return ChapterSynthesisResult(
            stitch=stitch,
            cache_hits=cache_hits,
            synthesized_count=synthesized_count,
            segment_outputs=outputs,
        )

    def _import_external_narration(
        self,
        project: Project,
        narration_wav: Path,
        provider: TTSProvider,
        *,
        apply_loudnorm: bool,
    ) -> ChapterSynthesisResult:
        src_path = project.tts_config.imported_audio_path.strip()
        if not src_path:
            raise TTSError("Vui lòng chọn file audio (.wav/.mp3) đã có sẵn trên máy.")
        req = SynthesisRequest(
            text="__local_import__",
            voice_id="local_import",
            sample_rate=project.tts_config.sample_rate,
            extra={"imported_audio_path": src_path},
        )
        res = provider.synthesize_segment(req)
        raw_wav = narration_wav.with_name("narration_imported_raw.wav")
        duration_ms = normalize_audio_to_wav(
            res.audio_bytes,
            res.audio_format,
            raw_wav,
            target_sample_rate=project.tts_config.sample_rate,
            ffmpeg_path=self._ffmpeg_path,
        )
        used_norm = False
        if apply_loudnorm:
            from src.tts.stitcher import normalize_loudness_wav

            used_norm = normalize_loudness_wav(
                raw_wav,
                narration_wav,
                target_lufs=project.tts_config.target_lufs,
                sample_rate=project.tts_config.sample_rate,
                ffmpeg_path=self._ffmpeg_path,
            )
            raw_wav.unlink(missing_ok=True)
        else:
            raw_wav.replace(narration_wav)

        timings_path = narration_wav.with_name("narration_timings.json")
        timings_path.write_text(
            json.dumps(
                {
                    "total_duration_ms": duration_ms,
                    "sample_rate": project.tts_config.sample_rate,
                    "segments": [],
                    "words": [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        project.timeline.duration_ms = duration_ms
        stitch = StitchResult(
            output_wav_path=narration_wav,
            timings_json_path=timings_path,
            total_duration_ms=duration_ms,
            sample_rate=project.tts_config.sample_rate,
            normalized_with_ffmpeg=used_norm,
        )
        return ChapterSynthesisResult(stitch=stitch, cache_hits=0, synthesized_count=1)

