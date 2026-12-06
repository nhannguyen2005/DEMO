"""Unit tests for SQLite BatchDatabase (WAL + crash recovery) and BatchTemplate + importers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ai.glossary import GlossaryStore
from src.batch.db import BatchDatabase, BatchItem
from src.batch.template import (
    BatchTemplate,
    apply_template_to_project,
    discover_chapter_files,
    load_template,
    natural_sort_key,
    save_template,
    split_chapters_from_text,
    split_story_file_to_chapters,
)
from src.core.models import GlossaryEntry, OverlayItem, Project
from src.core.project_store import GLOSSARY_FILENAME, ProjectStore


def test_natural_sort_and_discover_chapter_files(tmp_path: Path) -> None:
    folder = tmp_path / "novel_cn"
    folder.mkdir()
    for name in ("chuong_10.txt", "chuong_2.txt", "chuong_1.txt", "chuong_20.txt", "ignore.png"):
        (folder / name).write_text("第一章 测试内容", encoding="utf-8")

    discovered = discover_chapter_files(folder)
    assert [title for _, title, _ in discovered] == [
        "chuong_1",
        "chuong_2",
        "chuong_10",
        "chuong_20",
    ]
    assert [idx for idx, _, _ in discovered] == [1, 2, 3, 4]
    assert natural_sort_key("ch2") < natural_sort_key("ch10")


@pytest.mark.parametrize(
    ("raw_text", "expected_count"),
    [
        (
            "第一章 灵根觉醒\n王林站在山巅。\n\n第2章 踏入仙途\n风起云涌。\n\n第10章 试炼开始\n剑光闪烁。",
            3,
        ),
        (
            "Chương 1: Khởi đầu\nGió đêm se lạnh.\n\nChương 2: Thử thách\nÁnh trăng sáng rực.",
            2,
        ),
    ],
    ids=["chinese_headings", "vietnamese_headings"],
)
def test_split_chapters_from_text_and_file(
    tmp_path: Path, raw_text: str, expected_count: int
) -> None:
    chapters = split_chapters_from_text(raw_text)
    assert len(chapters) == expected_count

    big_file = tmp_path / "full_novel.txt"
    big_file.write_text(raw_text, encoding="utf-8")
    written = split_story_file_to_chapters(big_file, tmp_path / "splits")
    assert len(written) == expected_count
    for _, _, path in written:
        assert path.is_file()
        assert path.read_text(encoding="utf-8").strip()


def test_batch_template_round_trip_rotation_and_secret_rejection(tmp_path: Path) -> None:
    store = ProjectStore()
    project, project_dir = store.create_project(tmp_path / "projects", "Template Master", "16:9")
    logo = project_dir / "assets" / "logo.png"
    logo.write_bytes(b"fake-png")
    bg1 = tmp_path / "bg_01.mp4"
    bg2 = tmp_path / "bg_02.mp4"
    bg1.write_bytes(b"vid1")
    bg2.write_bytes(b"vid2")

    project.timeline.overlays.append(
        OverlayItem(kind="image", source_path="assets/logo.png", x=0.8, y=0.05, w=0.15, h=0.15)
    )
    GlossaryStore().save(
        project_dir / GLOSSARY_FILENAME,
        [GlossaryEntry(source="王林", target="Vương Lâm", category="character")],
    )

    tpl = BatchTemplate.from_project(
        project,
        project_dir,
        export_modes=["16:9", "9:16"],
        background_mode="rotate_folder",
        background_pool=[str(bg1), str(bg2)],
    )
    tpl_path = tmp_path / "series.template.json"
    save_template(tpl, tpl_path, forbidden_secrets=["AIzaSyTopSecretKey999999999999"])
    loaded = load_template(tpl_path)

    assert loaded.export_modes == ["16:9", "9:16"]
    assert len(loaded.glossary) == 1
    assert loaded.glossary[0].target == "Vương Lâm"
    assert Path(loaded.overlays[0].source_path).is_absolute()

    # Rotate background pool deterministically across chapter indices 1, 2, 3.
    assert loaded.pick_background_for_chapter(1) == str(bg1.resolve())
    assert loaded.pick_background_for_chapter(2) == str(bg2.resolve())
    assert loaded.pick_background_for_chapter(3) == str(bg1.resolve())

    # Apply template to a fresh chapter project.
    ch_dir = tmp_path / "projects" / "ch02"
    store.ensure_project_layout(ch_dir)
    ch_proj = Project(name="Chương 02")
    apply_template_to_project(loaded, ch_proj, ch_dir, chapter_index=2)
    assert ch_proj.timeline.video_clips[0].source_path == str(bg2.resolve())
    assert len(GlossaryStore().load(ch_dir / GLOSSARY_FILENAME)) == 1

    # Secret leak guard must refuse saving any template containing an API key.
    leaked = loaded.model_copy(
        update={"name": "Leaky AIzaSySecretKey123456789012345678901"}
    )
    with pytest.raises(ValueError, match="API key"):
        save_template(leaked, tmp_path / "bad.json")


def test_batch_database_wal_checkpoint_and_crash_recovery(tmp_path: Path) -> None:
    db = BatchDatabase(tmp_path / "queue.db")
    try:
        # Verify WAL journal mode is active for crash safety.
        mode = db._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        job = db.create_job("Tiên Nghịch Batch", tmp_path / "tpl.json")
        it1 = BatchItem(
            job_id=job.id,
            chapter_index=1,
            chapter_title="Chương 1",
            source_path=str(tmp_path / "c1.txt"),
            stage="TTS_DONE",
            status="RUNNING",  # simulates abrupt crash while running SUB_DONE!
        )
        it2 = BatchItem(
            job_id=job.id,
            chapter_index=2,
            chapter_title="Chương 2",
            source_path=str(tmp_path / "c2.txt"),
            stage="POLISHED",
            status="FAILED",
            retry_count=1,
            error_message="Network timeout",
        )
        db.add_items([it1, it2])
        db.update_job_status(job.id, "RUNNING")

        recovered = db.recover_interrupted_items()
        assert recovered == 1

        reloaded_1 = db.get_item(it1.id)
        assert reloaded_1 is not None
        assert reloaded_1.status == "PENDING"
        assert reloaded_1.stage == "TTS_DONE"  # Checkpoint strictly preserved!

        retried = db.reset_failed_items_for_retry(job.id)
        assert retried == 1
        reloaded_2 = db.get_item(it2.id)
        assert reloaded_2 is not None
        assert reloaded_2.status == "PENDING"
        assert reloaded_2.stage == "POLISHED"  # Failed chapter keeps POLISHED checkpoint!
        assert reloaded_2.error_message is None
    finally:
        db.close()
