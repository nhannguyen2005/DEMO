"""Isolated faster-whisper (CTranslate2) worker for optional Vietnamese word-level subtitle alignment."""

from __future__ import annotations

import gc
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from workers.protocol import (  # noqa: E402
    WorkerProgressEvent,
    WorkerResponse,
    parse_request_line,
)

ALLOWED_MODEL_SIZES = frozenset({"tiny", "base", "small", "medium", "large-v3-turbo"})


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _detect_device() -> tuple[str, str]:
    if importlib.util.find_spec("ctranslate2") is not None:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    return "cpu", "int8"


def _clear_vram() -> None:
    gc.collect()
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class WhisperWorkerSession:
    """Loads one faster-whisper model on demand and frees VRAM on unload/shutdown."""

    def __init__(self) -> None:
        self._model: Any = None
        self._loaded_size: str = ""

    def unload(self) -> None:
        self._model = None
        self._loaded_size = ""
        _clear_vram()

    def ping(self) -> dict[str, Any]:
        device, compute_type = _detect_device()
        backends = ["faster_whisper"] if importlib.util.find_spec("faster_whisper") else []
        return {
            "worker": "whisper",
            "python": sys.version.split()[0],
            "device": device,
            "compute_type": compute_type,
            "backends": backends,
            "loaded_model": self._loaded_size,
        }

    def transcribe(self, req_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        audio_wav = Path(str(payload.get("audio_wav", "")))
        language = str(payload.get("language", "vi") or "vi")
        model_size = str(payload.get("model_size", "small") or "small").strip()
        word_timestamps = bool(payload.get("word_timestamps", True))

        if model_size not in ALLOWED_MODEL_SIZES:
            raise ValueError(
                f"model_size không hợp lệ: '{model_size}' (chọn trong {sorted(ALLOWED_MODEL_SIZES)})."
            )
        if not audio_wav.is_file():
            raise FileNotFoundError(f"Không tìm thấy file audio để nhận diện phụ đề: {audio_wav}")

        if importlib.util.find_spec("faster_whisper") is None:
            raise RuntimeError(
                "Chưa cài faster-whisper trong worker tách biệt (workers/whisper). "
                "Hãy chạy: uv sync --python 3.11 --project workers/whisper && "
                "uv pip install --python workers/whisper/.venv/Scripts/python.exe faster-whisper"
            )

        from faster_whisper import WhisperModel

        device, compute_type = _detect_device()
        t0 = time.perf_counter()

        if self._model is None or self._loaded_size != model_size:
            self.unload()
            _emit(
                WorkerProgressEvent(
                    id=req_id, percent=20, message=f"Đang nạp faster-whisper ({model_size})..."
                ).to_json_line()
            )
            self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
            self._loaded_size = model_size

        _emit(
            WorkerProgressEvent(
                id=req_id, percent=50, message="Đang căn chỉnh mốc thời gian phụ đề..."
            ).to_json_line()
        )
        segments_iter, _info = self._model.transcribe(
            str(audio_wav),
            language=language,
            word_timestamps=word_timestamps,
            vad_filter=True,
        )

        segments_out: list[dict[str, Any]] = []
        words_out: list[dict[str, Any]] = []
        for seg in segments_iter:
            start_ms = max(0, int(round(seg.start * 1000.0)))
            end_ms = max(start_ms, int(round(seg.end * 1000.0)))
            text = seg.text.strip()
            if text:
                segments_out.append({"text": text, "start_ms": start_ms, "end_ms": end_ms})
            for word in getattr(seg, "words", None) or []:
                w_text = str(word.word).strip()
                if not w_text:
                    continue
                ws = max(0, int(round(word.start * 1000.0)))
                we = max(ws, int(round(word.end * 1000.0)))
                words_out.append({"word": w_text, "start_ms": ws, "end_ms": we})

        inference_ms = int(round((time.perf_counter() - t0) * 1000.0))
        return {
            "segments": segments_out,
            "words": words_out,
            "inference_ms": inference_ms,
            "device": device,
            "model_size": model_size,
        }


def main() -> int:
    session = WhisperWorkerSession()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = ""
        try:
            req = parse_request_line(line)
            req_id = req.id
            if req.cmd == "ping":
                _emit(WorkerResponse(id=req_id, ok=True, result=session.ping()).to_json_line())
            elif req.cmd == "transcribe":
                res = session.transcribe(req_id, req.payload)
                _emit(WorkerResponse(id=req_id, ok=True, result=res).to_json_line())
            elif req.cmd == "unload":
                session.unload()
                _emit(WorkerResponse(id=req_id, ok=True, result={"unloaded": True}).to_json_line())
            elif req.cmd == "shutdown":
                session.unload()
                _emit(WorkerResponse(id=req_id, ok=True, result={"bye": True}).to_json_line())
                return 0
            else:
                _emit(
                    WorkerResponse(
                        id=req_id,
                        ok=False,
                        error=f"Lệnh không hỗ trợ trên Whisper worker: {req.cmd}",
                    ).to_json_line()
                )
        except Exception as exc:
            _emit(WorkerResponse(id=req_id, ok=False, error=str(exc)).to_json_line())
    session.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

