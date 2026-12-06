"""Subprocess contract tests for workers/protocol.py, WorkerProcessClient, WorkerManager, and real workers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.tts.worker_client import (
    WorkerError,
    WorkerManager,
    WorkerNotInstalledError,
    WorkerProcessClient,
    WorkerTimeoutError,
)
from workers.protocol import (
    WorkerProgressEvent,
    WorkerRequest,
    WorkerResponse,
    parse_request_line,
    parse_worker_output_line,
)

_STUB_WORKER_CODE = """
import json, sys, time
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req["id"]
    cmd = req["cmd"]
    payload = req.get("payload", {})
    if cmd == "ping":
        # Emit stray non-JSON stdout + stderr noise to verify protocol resilience.
        print("PyTorch noisy banner line", flush=True)
        print("stderr diagnostic line", file=sys.stderr, flush=True)
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"worker": "stub", "device": "cpu", "backends": ["stub"]}}), flush=True)
    elif cmd == "work":
        print(json.dumps({"v": 1, "id": rid, "event": "progress", "percent": 50, "message": "halfway"}), flush=True)
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"echo": payload.get("msg", "")}}), flush=True)
    elif cmd == "fail":
        print(json.dumps({"v": 1, "id": rid, "ok": False, "error": "simulated failure"}), flush=True)
    elif cmd == "slow":
        time.sleep(5.0)
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {}}), flush=True)
    elif cmd == "shutdown":
        print(json.dumps({"v": 1, "id": rid, "ok": True, "result": {"bye": True}}), flush=True)
        sys.exit(0)
"""


def test_protocol_serialization_and_noise_tolerance() -> None:
    req = WorkerRequest(cmd="convert", payload={"f0_up_key": 2})
    parsed_req = parse_request_line(req.to_json_line())
    assert parsed_req.id == req.id
    assert parsed_req.cmd == "convert"
    assert parsed_req.payload["f0_up_key"] == 2

    prog = WorkerProgressEvent(id=req.id, percent=45, message="running")
    assert parse_worker_output_line(prog.to_json_line()) == prog

    resp = WorkerResponse(id=req.id, ok=True, result={"duration_ms": 1200})
    assert parse_worker_output_line(resp.to_json_line()) == resp

    assert parse_worker_output_line("Random PyTorch stdout warning") is None
    assert parse_worker_output_line("") is None


def test_worker_client_progress_errors_timeout_and_cleanup(tmp_path: Path) -> None:
    stub = tmp_path / "stub_worker.py"
    stub.write_text(_STUB_WORKER_CODE, encoding="utf-8")

    client = WorkerProcessClient("stub", [sys.executable, str(stub)])
    try:
        ping_res = client.send("ping", timeout_sec=10.0)
        assert ping_res["worker"] == "stub"
        assert client.is_running

        seen_progress: list[tuple[int, str]] = []
        work_res = client.send(
            "work",
            {"msg": "xin chào"},
            timeout_sec=10.0,
            progress_cb=lambda pct, msg: seen_progress.append((pct, msg)),
        )
        assert work_res["echo"] == "xin chào"
        assert seen_progress == [(50, "halfway")]

        with pytest.raises(WorkerError, match="simulated failure"):
            client.send("fail", timeout_sec=10.0)

        # Timeout must forcefully clean up the stuck subprocess.
        with pytest.raises(WorkerTimeoutError):
            client.send("slow", timeout_sec=0.35)
        assert not client.is_running
    finally:
        client.stop(graceful=True)


def test_worker_manager_enforces_single_active_gpu_worker(tmp_path: Path) -> None:
    stub = tmp_path / "stub_worker.py"
    stub.write_text(_STUB_WORKER_CODE, encoding="utf-8")

    manager = WorkerManager(
        tmp_path,
        command_overrides={
            "rvc": [sys.executable, str(stub)],
            "tts_clone": [sys.executable, str(stub)],
        },
    )
    try:
        rvc_ping = manager.request("rvc", "ping", timeout_sec=10.0)
        assert rvc_ping["worker"] == "stub"
        rvc_client = manager._clients["rvc"]
        assert rvc_client.is_running

        # Requesting tts_clone MUST shut down rvc first to protect 6 GB VRAM.
        zs_ping = manager.request("tts_clone", "ping", timeout_sec=10.0)
        assert zs_ping["worker"] == "stub"
        assert not rvc_client.is_running
        assert "rvc" not in manager._clients
        assert manager._clients["tts_clone"].is_running

        with pytest.raises(WorkerNotInstalledError):
            manager.request("nonexistent_worker", "ping")
    finally:
        manager.shutdown_all()
    assert not manager._clients


def test_real_rvc_and_zeroshot_worker_scripts_respond_to_ping_and_shutdown() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    manager = WorkerManager(
        repo_root,
        command_overrides={
            "rvc": [sys.executable, str(repo_root / "workers" / "rvc" / "worker.py")],
            "tts_clone": [sys.executable, str(repo_root / "workers" / "tts_clone" / "worker.py")],
            "whisper": [sys.executable, str(repo_root / "workers" / "whisper" / "worker.py")],
        },
    )
    try:
        rvc_info = manager.request("rvc", "ping", timeout_sec=10.0)
        assert rvc_info["worker"] == "rvc"
        assert "device" in rvc_info
        assert isinstance(rvc_info["backends"], list)
        assert manager.request("rvc", "unload", timeout_sec=10.0)["unloaded"] is True

        zs_info = manager.request("tts_clone", "ping", timeout_sec=10.0)
        assert zs_info["worker"] == "tts_clone"
        assert "device" in zs_info
        assert manager.request("tts_clone", "unload", timeout_sec=10.0)["unloaded"] is True

        wh_info = manager.request("whisper", "ping", timeout_sec=10.0)
        assert wh_info["worker"] == "whisper"
        assert manager.request("whisper", "unload", timeout_sec=10.0)["unloaded"] is True

        # Input validation guards must fail fast before loading heavy models.
        with pytest.raises(WorkerError, match="f0_up_key"):
            manager.request("rvc", "convert", {"f0_up_key": 99}, timeout_sec=10.0)
        with pytest.raises(WorkerError, match="speed"):
            manager.request(
                "tts_clone",
                "synthesize",
                {"text": "Xin chào", "speed": 9.5},
                timeout_sec=10.0,
            )
        with pytest.raises(WorkerError, match="model_size"):
            manager.request(
                "whisper",
                "transcribe",
                {"audio_wav": "x.wav", "model_size": "invalid-size"},
                timeout_sec=10.0,
            )
    finally:
        manager.shutdown_all()

