"""Tests for AppConfig persistence and FFmpeg path resolution priority."""

from __future__ import annotations

from pathlib import Path

from src.core.config import AppConfig, ConfigStore, resolve_ffmpeg_paths


def test_config_store_round_trip(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "data" / "config.json")
    default_cfg = store.load()
    assert default_cfg.max_gpu_workers == 1

    cfg = AppConfig(ffmpeg_path=r"D:\custom\ffmpeg.exe", projects_root="my_projects")
    store.save(cfg)
    reloaded = store.load()
    assert reloaded.ffmpeg_path == r"D:\custom\ffmpeg.exe"
    assert reloaded.projects_root == "my_projects"


def test_resolve_ffmpeg_prefers_configured_path_and_sibling_ffprobe(tmp_path: Path) -> None:
    bin_dir = tmp_path / "ffmpeg_bin"
    bin_dir.mkdir()
    fake_ffmpeg = bin_dir / "ffmpeg.exe"
    fake_ffprobe = bin_dir / "ffprobe.exe"
    fake_ffmpeg.write_bytes(b"")
    fake_ffprobe.write_bytes(b"")

    ff, fp = resolve_ffmpeg_paths(
        configured_ffmpeg=str(fake_ffmpeg),
        configured_ffprobe="",
        extra_candidates=(),
    )
    assert ff == str(fake_ffmpeg)
    assert fp == str(fake_ffprobe)

