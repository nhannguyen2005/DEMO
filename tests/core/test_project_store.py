"""Tests for atomic project.json persistence, scaffolding, and secret leak prevention."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.project_store import PROJECT_FILENAME, ProjectStore, slugify_project_name


def test_slugify_vietnamese_project_name() -> None:
    assert slugify_project_name("Tiên Nghịch — Chương 01: Đỉnh Núi") == "tien-nghich-chuong-01-dinh-nui"
    assert slugify_project_name("   ") == "story-project"


def test_create_save_load_and_backup_project(tmp_path: Path) -> None:
    store = ProjectStore()
    project, project_dir = store.create_project(tmp_path, "Phàm Nhân Tu Tiên - C01", aspect_ratio="9:16")

    assert (project_dir / PROJECT_FILENAME).is_file()
    assert (project_dir / "glossary.json").is_file()
    assert (project_dir / "assets").is_dir()
    assert (project_dir / "cache" / "tts").is_dir()
    assert (project_dir / "exports").is_dir()
    assert project.aspect_ratio == "9:16"

    project.source.chinese_text = "第一章 山边小村"
    store.save_project(project, project_dir)
    assert (project_dir / f"{PROJECT_FILENAME}.bak").is_file()

    loaded, loaded_dir = store.load_project(project_dir)
    assert loaded_dir == project_dir
    assert loaded.source.chinese_text == "第一章 山边小村"

    # Creating a second project with the same name avoids clobbering the first.
    _, second_dir = store.create_project(tmp_path, "Phàm Nhân Tu Tiên - C01")
    assert second_dir != project_dir
    listed = store.list_projects(tmp_path)
    assert len(listed) == 2


def test_save_project_blocks_accidental_secret_leak(tmp_path: Path) -> None:
    store = ProjectStore()
    project, project_dir = store.create_project(tmp_path, "Secret Guard Test")
    project.source.polished_text = "Leaked key AIzaSyFakeKeyThatMustNeverBeSaved12345"

    with pytest.raises(ValueError, match="API key or secret"):
        store.save_project(project, project_dir)

