"""Stdlib-only NDJSON protocol shared between root GUI (Py 3.12) and ML workers (Py 3.10/3.11)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class WorkerRequest:
    """Single JSON line sent to a worker subprocess via stdin."""

    cmd: str
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex[:12])

    def to_json_line(self) -> str:
        return json.dumps(
            {
                "v": PROTOCOL_VERSION,
                "id": self.id,
                "cmd": self.cmd,
                "payload": self.payload,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class WorkerResponse:
    """Final JSON response line emitted by a worker subprocess on stdout."""

    id: str
    ok: bool
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_json_line(self) -> str:
        obj: dict[str, Any] = {"v": PROTOCOL_VERSION, "id": self.id, "ok": self.ok}
        if self.ok:
            obj["result"] = self.result
        else:
            obj["error"] = self.error
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class WorkerProgressEvent:
    """Optional intermediate progress JSON line emitted while a command executes."""

    id: str
    percent: int
    message: str

    def to_json_line(self) -> str:
        return json.dumps(
            {
                "v": PROTOCOL_VERSION,
                "id": self.id,
                "event": "progress",
                "percent": max(0, min(100, int(self.percent))),
                "message": self.message,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


def parse_request_line(line: str) -> WorkerRequest:
    data = json.loads(line)
    if not isinstance(data, dict) or "cmd" not in data:
        raise ValueError("Invalid worker request JSON: missing 'cmd'")
    payload = data.get("payload")
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError("Invalid worker request JSON: 'payload' must be a JSON object")
    return WorkerRequest(
        id=str(data.get("id") or uuid4().hex[:12]),
        cmd=str(data["cmd"]),
        payload=payload,
    )


def parse_worker_output_line(line: str) -> WorkerResponse | WorkerProgressEvent | None:
    """Parse one stdout line from a worker; ignores non-JSON stray noise lines."""
    stripped = line.strip()
    if not stripped or not stripped.startswith("{"):
        return None
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    req_id = str(data.get("id") or "")
    if data.get("event") == "progress":
        return WorkerProgressEvent(
            id=req_id,
            percent=int(data.get("percent", 0)),
            message=str(data.get("message", "")),
        )
    if "ok" in data:
        res = data.get("result")
        return WorkerResponse(
            id=req_id,
            ok=bool(data["ok"]),
            result=res if isinstance(res, dict) else {},
            error=str(data.get("error", "")),
        )
    return None

