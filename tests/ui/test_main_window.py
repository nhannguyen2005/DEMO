"""Headless pytest-qt smoke tests for MainWindow and SettingsDialog."""

from __future__ import annotations

from pathlib import Path

from pytestqt.qtbot import QtBot

from src.app.container import AppContainer
from src.core.api_probe import ApiCheckResult
from src.core.secrets import InMemorySecretBackend, SecretKey, SecretStore
from src.ui.main_window import MainWindow
from src.ui.widgets.script_workspace import ScriptWorkspace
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

    # Verify async API Key connection check buttons in SettingsDialog and Tab 1 ScriptWorkspace.
    probe_dlg = SettingsDialog(
        container,
        gemini_checker=lambda keys: [
            ApiCheckResult(f"Gemini Key #{i}", True, "ok", 120, "Kết nối thành công (120 ms).")
            for i, _ in enumerate(keys, start=1)
        ],
        tts_checker=lambda sid, _vals: ApiCheckResult(
            sid, True, "ok", 95, "Kết nối thành công (95 ms)."
        ),
        tts_all_checker=lambda _vals: [
            ApiCheckResult("ElevenLabs", True, "ok", 95, "Kết nối thành công (95 ms).")
        ],
        parent=window,
    )
    qtbot.addWidget(probe_dlg)
    probe_dlg.test_gemini_keys()
    qtbot.waitUntil(lambda: not probe_dlg._probing, timeout=5_000)
    assert "✓ Gemini Key #1" in probe_dlg._gemini_check_result.toPlainText()
    assert "✓ Gemini Key #2" in probe_dlg._gemini_check_result.toPlainText()

    probe_dlg.test_all_tts_keys()
    qtbot.waitUntil(lambda: not probe_dlg._probing, timeout=5_000)
    assert "✓ ElevenLabs" in probe_dlg._tts_check_result.toPlainText()

    script_ws = ScriptWorkspace(
        container,
        api_checker=lambda keys: [
            ApiCheckResult("Gemini Key #1", True, "ok", 80, "Kết nối thành công (80 ms).")
            for _ in keys
        ],
        model_lister=lambda _key: ["gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3.8-flash"],
    )
    qtbot.addWidget(script_ws)
    script_ws.check_gemini_connection(show_dialog=False)
    qtbot.waitUntil(lambda: not script_ws._running, timeout=5_000)
    assert "2/2 Gemini Key" in script_ws._progress_label.text()

    script_ws.refresh_gemini_models()
    qtbot.waitUntil(lambda: not script_ws._running, timeout=5_000)
    assert script_ws._model_combo.count() == 3
    assert script_ws._model_combo.currentText() == "gemini-3.5-flash-lite"

    container.shutdown()


