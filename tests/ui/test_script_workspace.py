"""Headless pytest-qt tests for ScriptWorkspace async Gemini workflow, Glossary, Diff & Segments."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pytestqt.qtbot import QtBot

from src.ai.gemini_client import GenerationResult
from src.ai.glossary import GlossaryStore
from src.app.container import AppContainer
from src.core.secrets import InMemorySecretBackend, SecretStore
from src.ui.widgets.script_workspace import ScriptWorkspace


class _FakeUITextGenerator:
    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        if "Chỉ trả về duy nhất một mảng JSON hợp lệ" in prompt:
            return GenerationResult(
                text='[{"source": "韩立", "target": "Hàn Lập", "category": "character", "notes": "nhân vật chính"}]',
                model=model,
                input_tokens=30,
                output_tokens=15,
            )
        if "NỘI DUNG TIẾNG TRUNG CẦN DỊCH" in prompt:
            return GenerationResult(
                text="Hàn Lập nhìn bầu trời đêm.",
                model=model,
                input_tokens=40,
                output_tokens=20,
            )
        if "NỘI DUNG CẦN VIẾT LẠI" in prompt:
            return GenerationResult(
                text="Giữa màn đêm tĩnh lặng, Hàn Lập ngước mắt nhìn lên bầu trời đầy sao.",
                model=model,
                input_tokens=45,
                output_tokens=25,
            )
        return GenerationResult(
            text="Giữa màn đêm tĩnh lặng, Hàn Lập ngước mắt nhìn lên bầu trời đầy sao. [pause:0.9s]\n\nCơn gió khẽ lướt qua vai áo. [pause:0.5s]",
            model=model,
            input_tokens=50,
            output_tokens=30,
        )


def test_script_workspace_end_to_end_import_pipeline_glossary_and_save(
    qtbot: QtBot, tmp_path: Path
) -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=secrets,
        probe_hardware=False,
    )
    _, project_dir = container.create_project("Phàm Nhân - C01")

    workspace = ScriptWorkspace(
        container,
        generator_factory=lambda: _FakeUITextGenerator(),
    )
    qtbot.addWidget(workspace)

    # Import a Chinese chapter file with junk line.
    cn_file = tmp_path / "ch01.txt"
    cn_file.write_text("韩立望着夜空。\n求收藏！求推荐！\n微风拂过。", encoding="utf-8")
    workspace.import_story_file(cn_file)
    assert "求收藏" not in workspace._cn_edit.toPlainText()
    assert "韩立望着夜空。" in workspace._cn_edit.toPlainText()

    # Run full pipeline asynchronously off main thread and wait until done.
    workspace.run_full_pipeline()
    qtbot.waitUntil(lambda: not workspace._running, timeout=5000)

    assert "Hàn Lập nhìn bầu trời đêm." in workspace._translated_edit.toPlainText()
    assert "[pause:0.9s]" in workspace._final_edit.toPlainText()
    assert workspace._segments_table.rowCount() == 2
    assert container.current_project is not None
    assert len(container.current_project.segments) == 2
    assert container.current_project.segments[0].pause_after_ms == 900

    # AI-suggested glossary term appears and persists to glossary.json when applied.
    assert workspace._suggestion_frame.isVisibleTo(workspace) is False or len(workspace._pending_suggestions) == 1
    assert len(workspace._pending_suggestions) == 1
    workspace.apply_suggested_glossary()
    saved_glossary = GlossaryStore().load(project_dir / "glossary.json")
    assert len(saved_glossary) == 1
    assert saved_glossary[0].source == "韩立"
    assert saved_glossary[0].target == "Hàn Lập"

    # Diff view computes non-zero change percentage.
    workspace.refresh_diff_view()
    assert "Khác biệt:" in workspace._diff_stats_label.text()

    # Saving and reloading project preserves all Pass 1 outputs cleanly.
    container.save_current_project()
    reloaded, _ = container.project_store.load_project(project_dir)
    assert "Hàn Lập" in reloaded.source.translated_text
    assert "bầu trời đầy sao" in reloaded.source.rewritten_text
    assert len(reloaded.segments) == 2

