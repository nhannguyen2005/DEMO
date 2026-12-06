"""Headless pytest-qt smoke tests for MainWindow and SettingsDialog."""

from __future__ import annotations

from pathlib import Path

from pytestqt.qtbot import QtBot

from src.app.container import AppContainer
from src.core.secrets import InMemorySecretBackend, SecretKey, SecretStore
from src.ui.main_window import MainWindow
from src.ui.widgets.settings_dialog import SettingsDialog


def test_main_window_workspaces_project_lifecycle_and_settings(
    qtbot: QtBot, tmp_path: Path
) -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=secrets,
        probe_hardware=False,
    )
    window = MainWindow(container)
    qtbot.addWidget(window)

    # Switch through all 5 workspaces cleanly.
    for idx in range(5):
        window.switch_workspace(idx)
        assert window.current_workspace_index == idx

    # Create a project, switch aspect ratio to 9:16, and persist it.
    project_dir = window.create_project("Đấu Phá Thương Khung - C01", aspect_ratio="16:9")
    assert project_dir.is_dir()
    assert container.current_project is not None
    assert container.current_project.aspect_ratio == "16:9"

    idx_9_16 = window._aspect_combo.findData("9:16")
    window._aspect_combo.setCurrentIndex(idx_9_16)
    assert container.current_project.aspect_ratio == "9:16"
    assert container.current_project.resolution.width == 1080

    window.save_current_project()
    reloaded, _ = container.project_store.load_project(project_dir)
    assert reloaded.aspect_ratio == "9:16"
    assert reloaded.resolution.height == 1920

    # Save encrypted API keys via SettingsDialog without touching OS keyring.
    dialog = SettingsDialog(container, parent=window)
    qtbot.addWidget(dialog)
    dialog._gemini_keys_edit.setPlainText("AIzaSyUiTestKey123456789012345\nAIzaSyUiTestKeySecond123456789")
    dialog._tts_inputs[SecretKey.ELEVENLABS_API_KEY].setText("sk-elevenlabs-ui-test-12345")
    dialog._on_save()

    assert len(secrets.get_gemini_keys()) == 2
    assert secrets.get(SecretKey.ELEVENLABS_API_KEY) == "sk-elevenlabs-ui-test-12345"

    window.refresh_status_bar()
    assert "2" in window._gemini_status_pill.text()
    container.shutdown()


