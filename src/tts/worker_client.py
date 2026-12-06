"""Managed JSON-over-stdio subprocess client and exclusive-VRAM WorkerManager."""

from __future__ import annotations

import atexit
import collections
import contextlib
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from workers.protocol import (
    WorkerProgressEvent,
    WorkerRequest,
    WorkerResponse,
    parse_worker_output_line,
)

logger = logging.getLogger("audio_story_studio.tts.worker_client")


class WorkerError(RuntimeError):
    """Base error raised when communicating with an isolated ML worker subprocess."""


class WorkerNotInstalledError(WorkerError):
    """Raised when a worker's isolated uv virtual environment is not yet installed."""


class WorkerTimeoutError(WorkerError):
    """Raised when a worker request exceeds its timeout budget."""


@dataclass(frozen=True)
class WorkerStatus:
    """Health summary of an isolated worker environment."""

    name: str
    worker_dir: Path
    venv_python: Path | None
    installed: bool
    running: bool
    ping_ok: bool = False
    details: str = ""
    info: dict[str, Any] | None = None


def resolve_worker_python(worker_dir: Path) -> Path | None:
    """Return the isolated .venv Python executable inside workers/<name>/ if installed."""
    candidates = (
        worker_dir / ".venv" / "Scripts" / "python.exe",
        worker_dir / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_worker_setup_command(base_dir: Path, worker_name: str, python_ver: str = "3.11") -> list[str]:
    """Return the uv command to create/sync an isolated worker venv."""
    worker_dir = base_dir / "workers" / worker_name
    return ["uv", "sync", "--python", python_ver, "--project", str(worker_dir)]


class WorkerProcessClient:
    """Lifecycle and NDJSON request/response wrapper for a single worker subprocess."""

    def __init__(
        self,
        name: str,
        command: list[str],
        *,
        cwd: Path | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self._command = list(command)
        self._cwd = cwd
        self._env_overrides = dict(env_overrides or {})
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._io_lock = threading.Lock()
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def start(self) -> None:
        if self.is_running:
            return
        self._stdout_queue = queue.Queue()
        self._stderr_tail.clear()

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.update(self._env_overrides)

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(self._cwd) if self._cwd else None,
            env=env,
            creationflags=creation_flags,
        )

        self._stdout_thread = threading.Thread(
            target=self._drain_stdout,
            name=f"worker-{self.name}-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name=f"worker-{self.name}-stderr",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _drain_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._stdout_queue.put(line)
        finally:
            self._stdout_queue.put(None)

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for line in proc.stderr:
            cleaned = line.rstrip()
            if cleaned:
                self._stderr_tail.append(cleaned)

    def send(
        self,
        cmd: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_sec: float = 120.0,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Send one JSON command and wait for its matching response (serialized per worker)."""
        with self._io_lock:
            if not self.is_running:
                self.start()
            proc = self._proc
            assert proc is not None and proc.stdin is not None

            req = WorkerRequest(cmd=cmd, payload=payload or {})
            try:
                proc.stdin.write(req.to_json_line() + "\n")
                proc.stdin.flush()
            except OSError as exc:
                stderr_hint = self.stderr_summary()
                self.stop(graceful=False)
                raise WorkerError(
                    f"Ghi lệnh '{cmd}' tới worker '{self.name}' thất bại: {exc}. {stderr_hint}"
                ) from exc

            deadline = time.monotonic() + timeout_sec
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.stop(graceful=False)
                    raise WorkerTimeoutError(
                        f"Worker '{self.name}' quá thời gian ({timeout_sec:.0f}s) khi chạy lệnh '{cmd}'."
                    )
                try:
                    raw_line = self._stdout_queue.get(timeout=min(0.25, remaining))
                except queue.Empty:
                    if not self.is_running:
                        hint = self.stderr_summary()
                        raise WorkerError(
                            f"Worker '{self.name}' đã dừng đột ngột (exit={proc.returncode}). {hint}"
                        ) from None
                    continue

                if raw_line is None:
                    hint = self.stderr_summary()
                    raise WorkerError(
                        f"Worker '{self.name}' đóng luồng stdout trước khi trả kết quả '{cmd}'. {hint}"
                    )

                parsed = parse_worker_output_line(raw_line)
                if parsed is None:
                    continue
                if isinstance(parsed, WorkerProgressEvent):
                    if parsed.id == req.id and progress_cb is not None:
                        progress_cb(parsed.percent, parsed.message)
                    continue
                if isinstance(parsed, WorkerResponse) and parsed.id == req.id:
                    if not parsed.ok:
                        raise WorkerError(parsed.error or f"Worker '{self.name}' báo lỗi không rõ.")
                    return parsed.result

    def stderr_summary(self) -> str:
        if not self._stderr_tail:
            return ""
        tail = " | ".join(list(self._stderr_tail)[-5:])
        return f"Stderr: {tail}"

    def stop(self, *, graceful: bool = True, wait_sec: float = 3.0) -> None:
        """Cleanly shut down or force-kill the worker subprocess so VRAM & handles are freed."""
        proc = self._proc
        if proc is None:
            return
        try:
            if graceful and proc.poll() is None and proc.stdin is not None:
                with contextlib.suppress(OSError):
                    req = WorkerRequest(cmd="shutdown")
                    proc.stdin.write(req.to_json_line() + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=wait_sec)

            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2.0)

            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
            self._proc = None


class WorkerManager:
    """Manages isolated ML workers, ensuring at most ONE heavy worker holds RTX 4050 VRAM."""

    def __init__(
        self,
        base_dir: Path,
        *,
        command_overrides: dict[str, list[str]] | None = None,
    ) -> None:
        self._base_dir = base_dir.resolve()
        self._command_overrides = dict(command_overrides or {})
        self._clients: dict[str, WorkerProcessClient] = {}
        self._lock = threading.Lock()
        atexit.register(self.shutdown_all)

    def _build_command(self, worker_name: str) -> tuple[list[str], Path]:
        worker_dir = self._base_dir / "workers" / worker_name
        if worker_name in self._command_overrides:
            return list(self._command_overrides[worker_name]), self._base_dir

        venv_py = resolve_worker_python(worker_dir)
        worker_script = worker_dir / "worker.py"
        if venv_py is None or not worker_script.is_file():
            setup_cmd = " ".join(build_worker_setup_command(self._base_dir, worker_name))
            raise WorkerNotInstalledError(
                f"Worker '{worker_name}' chưa được cài môi trường tách biệt (.venv Python 3.11). "
                f"Hãy mở Cài đặt → Hệ thống & Workers bấm 'Cài đặt' hoặc chạy: {setup_cmd}"
            )
        return [str(venv_py), str(worker_script)], self._base_dir

    def request(
        self,
        worker_name: str,
        cmd: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_sec: float = 180.0,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Send command to target worker, automatically stopping any other active ML worker first."""
        with self._lock:
            # Strict 6 GB VRAM guard: shut down any OTHER running ML worker before launching this one.
            for other_name, other_client in list(self._clients.items()):
                if other_name != worker_name and other_client.is_running:
                    logger.info(
                        "Stopping idle worker '%s' to reclaim GPU VRAM before starting '%s'.",
                        other_name,
                        worker_name,
                    )
                    other_client.stop(graceful=True)
                    self._clients.pop(other_name, None)

            client = self._clients.get(worker_name)
            if client is None or not client.is_running:
                command, cwd = self._build_command(worker_name)
                env_overrides = {"PYTHONPATH": str(self._base_dir)}
                client = WorkerProcessClient(
                    worker_name, command, cwd=cwd, env_overrides=env_overrides
                )
                self._clients[worker_name] = client

        return client.send(cmd, payload, timeout_sec=timeout_sec, progress_cb=progress_cb)

    def inspect_status(self, worker_name: str, *, run_ping: bool = False) -> WorkerStatus:
        worker_dir = self._base_dir / "workers" / worker_name
        venv_py = resolve_worker_python(worker_dir)
        override = worker_name in self._command_overrides
        installed = override or (venv_py is not None and (worker_dir / "worker.py").is_file())
        with self._lock:
            client = self._clients.get(worker_name)
            running = bool(client and client.is_running)

        if not installed:
            return WorkerStatus(
                name=worker_name,
                worker_dir=worker_dir,
                venv_python=venv_py,
                installed=False,
                running=False,
                ping_ok=False,
                details="Chưa cài đặt (.venv chưa tồn tại)",
            )

        if not run_ping:
            return WorkerStatus(
                name=worker_name,
                worker_dir=worker_dir,
                venv_python=venv_py,
                installed=True,
                running=running,
                ping_ok=running,
                details="Đã cài đặt (.venv sẵn sàng)" if not running else "Đang chạy",
            )

        try:
            info = self.request(worker_name, "ping", timeout_sec=15.0)
            device = info.get("device", "unknown")
            backends = info.get("backends", [])
            details = f"OK · Device: {device} · Backends: {', '.join(backends) or 'chưa cài engine ML'}"
            return WorkerStatus(
                name=worker_name,
                worker_dir=worker_dir,
                venv_python=venv_py,
                installed=True,
                running=True,
                ping_ok=True,
                details=details,
                info=info,
            )
        except Exception as exc:
            return WorkerStatus(
                name=worker_name,
                worker_dir=worker_dir,
                venv_python=venv_py,
                installed=True,
                running=False,
                ping_ok=False,
                details=f"Lỗi ping: {exc}",
            )

    def unload_worker(self, worker_name: str) -> None:
        """Stop a specific worker subprocess to return 100% of its GPU VRAM to Windows."""
        with self._lock:
            client = self._clients.pop(worker_name, None)
        if client is not None:
            client.stop(graceful=True)

    def shutdown_all(self) -> None:
        """Gracefully shut down every managed worker subprocess (called on app exit)."""
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            with contextlib.suppress(Exception):
                client.stop(graceful=True)

