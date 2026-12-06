"""Canonical Pydantic v2 schemas for Audio Story Studio projects and timelines."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = 1

AspectRatio = Literal["16:9", "9:16"]
RewriteLevel = Literal["light", "medium", "deep"]
VideoFitMode = Literal["cover", "contain_blur", "contain_black"]
OverlayKind = Literal["image", "text"]
CloneMode = Literal["none", "zeroshot", "rvc"]
ZeroShotBackend = Literal["f5_tts_vn", "vieneu_tts", "xtts_v2"]
SubtitleSource = Literal["auto_timing", "faster_whisper", "manual"]
VideoCodec = Literal["h264_nvenc", "hevc_nvenc", "libx264"]
TTSProviderId = Literal[
    "edge_tts",
    "gemini_tts",
    "google_cloud_tts",
    "elevenlabs",
    "openai_tts",
    "vbee",
    "fpt_ai",
    "viettel_ai",
    "fish_audio",
    "minimax",
    "local_zeroshot",
    "local_rvc",
    "local_import",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


class Resolution(BaseModel):
    """Canvas and video export resolution."""

    width: int = Field(default=1920, ge=160, le=7680)
    height: int = Field(default=1080, ge=160, le=7680)
    fps: int = Field(default=30, ge=1, le=120)

    @classmethod
    def for_aspect_ratio(cls, aspect: AspectRatio, fps: int = 30) -> Resolution:
        if aspect == "9:16":
            return cls(width=1080, height=1920, fps=fps)
        return cls(width=1920, height=1080, fps=fps)


class GlossaryEntry(BaseModel):
    """Persistent Chinese-to-Vietnamese character/term mapping for a story series."""

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    category: Literal["character", "term", "title", "location", "other"] = "term"
    notes: str = ""


class ScriptSource(BaseModel):
    """All stages of chapter text from raw Chinese through polished audio script."""

    chinese_text: str = ""
    translated_text: str = ""
    rewritten_text: str = ""
    polished_text: str = ""


class AIConfig(BaseModel):
    """Gemini translation, copyright-safe rewrite, and audio-polishing settings."""

    model: str = "gemini-2.5-flash"
    rewrite_level: RewriteLevel = "medium"
    storytelling_style: str = "kể chuyện đêm khuya truyền cảm"
    glossary_path: str = "glossary.json"
    chunk_char_limit: int = Field(default=2500, ge=500, le=12000)
    context_overlap_chars: int = Field(default=300, ge=0, le=2000)


class Segment(BaseModel):
    """Single narrated sentence/paragraph with pacing controls and cached audio."""

    id: str = Field(default_factory=lambda: f"seg_{uuid4().hex[:8]}")
    order: int = Field(default=0, ge=0)
    text: str
    pause_before_ms: int = Field(default=0, ge=0, le=10000)
    pause_after_ms: int = Field(default=500, ge=0, le=10000)
    rate_percent: int = Field(default=0, ge=-50, le=100)
    pitch_semitones: float = Field(default=0.0, ge=-12.0, le=12.0)
    voice_override: str | None = None
    cache_key: str = ""
    audio_path: str = ""
    duration_ms: int = Field(default=0, ge=0)


class TTSConfig(BaseModel):
    """Speech synthesis and local voice cloning settings (no secrets stored here)."""

    provider: TTSProviderId = "edge_tts"
    base_voice_id: str = "vi-VN-NamMinhNeural"
    api_voice_id: str = ""
    rate_percent: int = Field(default=0, ge=-50, le=100)
    pitch_semitones: float = Field(default=0.0, ge=-12.0, le=12.0)
    clone_mode: CloneMode = "none"
    zeroshot_backend: ZeroShotBackend = "f5_tts_vn"
    reference_audio_path: str = ""
    rvc_model_path: str = ""
    rvc_index_path: str = ""
    rvc_pitch_shift: int = Field(default=0, ge=-12, le=12)
    rvc_index_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    rvc_protect: float = Field(default=0.33, ge=0.0, le=0.5)
    imported_audio_path: str = ""
    target_lufs: float = Field(default=-14.0, ge=-30.0, le=-5.0)
    sample_rate: int = Field(default=48000, ge=16000, le=96000)


class WordTiming(BaseModel):
    """Word-level audio timestamp for karaoke/tight subtitle sync."""

    word: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_order(self) -> WordTiming:
        if self.end_ms < self.start_ms:
            raise ValueError("WordTiming end_ms must be >= start_ms")
        return self


class SubtitleCue(BaseModel):
    """Single displayed subtitle block."""

    index: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    words: list[WordTiming] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_order(self) -> SubtitleCue:
        if self.end_ms < self.start_ms:
            raise ValueError("SubtitleCue end_ms must be >= start_ms")
        return self


class SubtitleConfig(BaseModel):
    """Vietnamese SRT/ASS subtitle layout and styling (normalized ratios)."""

    enabled: bool = True
    source: SubtitleSource = "auto_timing"
    font_family: str = "Be Vietnam Pro"
    font_size_ratio: float = Field(default=0.048, gt=0.0, le=0.25)
    primary_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    outline_width: int = Field(default=3, ge=0, le=12)
    bg_box_opacity: float = Field(default=0.45, ge=0.0, le=1.0)
    position_y_ratio: float = Field(default=0.86, ge=0.0, le=1.0)
    max_chars_per_line: int = Field(default=42, ge=10, le=100)
    cues: list[SubtitleCue] = Field(default_factory=list)


class VideoClip(BaseModel):
    """Background video or static image clip on track V1."""

    id: str = Field(default_factory=lambda: f"vid_{uuid4().hex[:8]}")
    source_path: str
    start_ms: int = Field(default=0, ge=0)
    end_ms: int = Field(default=0, ge=0)
    trim_in_ms: int = Field(default=0, ge=0)
    trim_out_ms: int = Field(default=0, ge=0)
    loop_to_fill: bool = True
    fit_mode: VideoFitMode = "cover"
    ken_burns: bool = False


class OverlayItem(BaseModel):
    """Logo, watermark, or text overlay with strictly normalized [0..1] geometry."""

    id: str = Field(default_factory=lambda: f"ov_{uuid4().hex[:8]}")
    kind: OverlayKind = "image"
    source_path: str = ""
    text: str = ""
    font_family: str = "Be Vietnam Pro"
    text_color: str = "#FFFFFF"
    start_ms: int = Field(default=0, ge=0)
    end_ms: int = Field(default=0, ge=0)
    pin_full_duration: bool = True
    x: float = Field(default=0.84, ge=0.0, le=1.0)
    y: float = Field(default=0.04, ge=0.0, le=1.0)
    w: float = Field(default=0.12, gt=0.0, le=1.0)
    h: float = Field(default=0.12, gt=0.0, le=1.0)
    opacity: float = Field(default=0.85, ge=0.0, le=1.0)
    rotation_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    z_index: int = 10


class BgmClip(BaseModel):
    """Background music or sound effect clip on track A2."""

    id: str = Field(default_factory=lambda: f"bgm_{uuid4().hex[:8]}")
    source_path: str
    start_ms: int = Field(default=0, ge=0)
    end_ms: int = Field(default=0, ge=0)
    loop_to_fill: bool = True
    volume: float = Field(default=0.18, ge=0.0, le=2.0)
    fade_in_ms: int = Field(default=2000, ge=0, le=30000)
    fade_out_ms: int = Field(default=3000, ge=0, le=30000)
    auto_ducking: bool = True


class Timeline(BaseModel):
    """Multi-track video/overlay/audio composition."""

    duration_ms: int = Field(default=0, ge=0)
    video_clips: list[VideoClip] = Field(default_factory=list)
    overlays: list[OverlayItem] = Field(default_factory=list)
    bgm_clips: list[BgmClip] = Field(default_factory=list)


class ExportPreset(BaseModel):
    """FFmpeg encoding configuration."""

    codec: VideoCodec = "h264_nvenc"
    preset: str = "p4"
    cq_or_crf: int = Field(default=21, ge=10, le=45)
    audio_bitrate: str = "192k"
    output_format: Literal["mp4", "mkv"] = "mp4"
    export_srt: bool = True
    export_ass: bool = False


class Project(BaseModel):
    """Canonical Audio Story Studio project saved as project.json."""

    schema_version: int = SCHEMA_VERSION
    project_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(default="Truyện mới", min_length=1)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    aspect_ratio: AspectRatio = "16:9"
    resolution: Resolution = Field(default_factory=lambda: Resolution.for_aspect_ratio("16:9"))
    source: ScriptSource = Field(default_factory=ScriptSource)
    ai_config: AIConfig = Field(default_factory=AIConfig)
    segments: list[Segment] = Field(default_factory=list)
    tts_config: TTSConfig = Field(default_factory=TTSConfig)
    subtitle_config: SubtitleConfig = Field(default_factory=SubtitleConfig)
    timeline: Timeline = Field(default_factory=Timeline)
    export_preset: ExportPreset = Field(default_factory=ExportPreset)

    def set_aspect_ratio(self, aspect: AspectRatio) -> None:
        """Switch canvas between 16:9 (YouTube) and 9:16 (TikTok/Shorts)."""
        self.aspect_ratio = aspect
        self.resolution = Resolution.for_aspect_ratio(aspect, fps=self.resolution.fps)
        self.subtitle_config.max_chars_per_line = 24 if aspect == "9:16" else 42

