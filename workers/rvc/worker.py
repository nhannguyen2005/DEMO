"""Isolated RVC (.pth + .index) voice conversion worker communicating via NDJSON over stdio."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is importable for shared stdlib-only workers.protocol.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from workers.protocol import (  # noqa: E402
    WorkerProgressEvent,
    WorkerResponse,
    parse_request_line,
)


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _detect_device() -> tuple[str, str | None, int | None]:
    if importlib.util.find_spec("torch") is None:
        return "cpu", None, None
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return "cuda:0", str(props.name), int(props.total_memory // (1024 * 1024))
    return "cpu", None, None


def _detect_backends() -> list[str]:
    found: list[str] = []
    if importlib.util.find_spec("rvc_python") is not None:
        found.append("rvc_python")
    if importlib.util.find_spec("infer_rvc_python") is not None:
        found.append("infer_rvc_python")
    return found


def _reset_peak_vram() -> None:
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


def _peak_vram_mib() -> float:
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    return 0.0


def _clear_cuda_cache() -> None:
    gc.collect()
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class RVCWorkerSession:
    """Keeps at most one RVC model loaded in VRAM and releases immediately on switch/unload."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._loaded_model_path: str = ""
        self._loaded_index_path: str = ""

    def unload(self) -> None:
        if self._engine is not None:
            if hasattr(self._engine, "unload_model"):
                with contextlib.suppress(Exception):
                    self._engine.unload_model()
            self._engine = None
        self._loaded_model_path = ""
        self._loaded_index_path = ""
        _clear_cuda_cache()

    def ping(self) -> dict[str, Any]:
        device, gpu_name, vram_mib = _detect_device()
        return {
            "worker": "rvc",
            "python": sys.version.split()[0],
            "device": device,
            "gpu_name": gpu_name,
            "vram_mib": vram_mib,
            "backends": _detect_backends(),
            "loaded_model": self._loaded_model_path,
        }

    def convert(self, req_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        input_wav = Path(str(payload.get("input_wav", "")))
        model_path = Path(str(payload.get("model_path", "")))
        index_raw = str(payload.get("index_path", "")).strip()
        index_path = Path(index_raw) if index_raw else None
        output_wav = Path(str(payload.get("output_wav", "")))
        f0_up_key = int(payload.get("f0_up_key", 0))
        f0_method = str(payload.get("f0_method", "rmvpe") or "rmvpe")
        index_rate = float(payload.get("index_rate", 0.5))
        protect = float(payload.get("protect", 0.33))

        if not (-12 <= f0_up_key <= 12):
            raise ValueError(f"f0_up_key phải nằm trong [-12, 12] (nhận {f0_up_key}).")
        if not (0.0 <= index_rate <= 1.0):
            raise ValueError(f"index_rate phải nằm trong [0.0, 1.0] (nhận {index_rate}).")
        if not (0.0 <= protect <= 0.5):
            raise ValueError(f"protect phải nằm trong [0.0, 0.5] (nhận {protect}).")
        if not input_wav.is_file():
            raise FileNotFoundError(f"Không tìm thấy audio đầu vào cho RVC: {input_wav}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file model RVC (.pth): {model_path}")
        if index_path is not None and not index_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file RVC .index: {index_path}")

        backends = _detect_backends()
        if not backends:
            raise RuntimeError(
                "Chưa cài gói suy luận RVC trong worker tách biệt (workers/rvc). "
                "Hãy chạy: uv pip install --python workers/rvc/.venv/Scripts/python.exe "
                "torch torchaudio --index-url https://download.pytorch.org/whl/cu124 && "
                "uv pip install --python workers/rvc/.venv/Scripts/python.exe rvc-python"
            )

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        device, _, _ = _detect_device()
        _reset_peak_vram()
        t0 = time.perf_counter()

        _emit(WorkerProgressEvent(id=req_id, percent=20, message="Đang nạp model RVC (.pth)...").to_json_line())

        try:
            if "rvc_python" in backends:
                self._run_rvc_python(
                    input_wav=input_wav,
                    model_path=model_path,
                    index_path=index_path,
                    output_wav=output_wav,
                    f0_up_key=f0_up_key,
                    f0_method=f0_method,
                    index_rate=index_rate,
                    protect=protect,
                    device=device,
                    req_id=req_id,
                )
            else:
                self._run_infer_rvc_python(
                    input_wav=input_wav,
                    model_path=model_path,
                    index_path=index_path,
                    output_wav=output_wav,
                    f0_up_key=f0_up_key,
                    f0_method=f0_method,
                    index_rate=index_rate,
                    protect=protect,
                    device=device,
                    req_id=req_id,
                )
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                self.unload()
                raise RuntimeError(
                    "GPU RTX 4050 (6 GB VRAM) bị tràn bộ nhớ khi chạy RVC. "
                    "Hệ thống đã tự giải phóng VRAM — hãy đóng các ứng dụng GPU khác và thử lại."
                ) from exc
            raise

        if not output_wav.is_file() or output_wav.stat().st_size <= 44:
            raise RuntimeError("RVC worker không tạo ra file WAV hợp lệ.")

        import soundfile as sf

        info = sf.info(str(output_wav))
        duration_ms = int(round((info.frames / max(1, info.samplerate)) * 1000.0))
        inference_ms = int(round((time.perf_counter() - t0) * 1000.0))
        rtf = round(inference_ms / max(1, duration_ms), 3)
        return {
            "output_wav": str(output_wav),
            "sample_rate": int(info.samplerate),
            "duration_ms": duration_ms,
            "inference_ms": inference_ms,
            "rtf": rtf,
            "peak_vram_mib": _peak_vram_mib(),
            "device": device,
        }

    def _run_rvc_python(
        self,
        *,
        input_wav: Path,
        model_path: Path,
        index_path: Path | None,
        output_wav: Path,
        f0_up_key: int,
        f0_method: str,
        index_rate: float,
        protect: float,
        device: str,
        req_id: str,
    ) -> None:
        from rvc_python.infer import RVCInference

        model_key = str(model_path.resolve())
        index_key = str(index_path.resolve()) if index_path else ""
        if self._engine is None or self._loaded_model_path != model_key or self._loaded_index_path != index_key:
            self.unload()
            self._engine = RVCInference(device=device)
            self._engine.load_model(model_key, index_path=index_key or None)
            self._loaded_model_path = model_key
            self._loaded_index_path = index_key

        self._engine.set_params(
            f0method=f0_method,
            f0up_key=f0_up_key,
            index_rate=index_rate,
            protect=protect,
        )
        _emit(WorkerProgressEvent(id=req_id, percent=60, message="Đang chuyển đổi giọng RVC...").to_json_line())
        self._engine.infer_file(str(input_wav), str(output_wav))

    def _run_infer_rvc_python(
        self,
        *,
        input_wav: Path,
        model_path: Path,
        index_path: Path | None,
        output_wav: Path,
        f0_up_key: int,
        f0_method: str,
        index_rate: float,
        protect: float,
        device: str,
        req_id: str,
    ) -> None:
        from infer_rvc_python import BaseLoader

        model_key = str(model_path.resolve())
        if self._engine is None or self._loaded_model_path != model_key:
            self.unload()
            self._engine = BaseLoader(only_cpu=(device == "cpu"), hubert_path=None, rmvpe_path=None)
            self._engine.apply_conf(
                tag="story_voice",
                file_model=model_key,
                pitch_algo=f0_method,
                pitch_lvl=f0_up_key,
                file_index=str(index_path.resolve()) if index_path else None,
                index_influence=index_rate,
                respiration_median_filtering=3,
                envelope_ratio=0.25,
                consonant_breath_protection=protect,
            )
            self._loaded_model_path = model_key

        _emit(WorkerProgressEvent(id=req_id, percent=60, message="Đang chuyển đổi giọng RVC...").to_json_line())
        result_paths = self._engine([str(input_wav)], ["story_voice"], overwrite=True)
        if result_paths:
            generated = Path(result_paths[0])
            if generated.is_file() and generated.resolve() != output_wav.resolve():
                output_wav.write_bytes(generated.read_bytes())


def main() -> int:
    session = RVCWorkerSession()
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
            elif req.cmd == "convert":
                result = session.convert(req_id, req.payload)
                _emit(WorkerResponse(id=req_id, ok=True, result=result).to_json_line())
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
                        id=req_id, ok=False, error=f"Lệnh không hỗ trợ trên RVC worker: {req.cmd}"
                    ).to_json_line()
                )
        except Exception as exc:
            _emit(WorkerResponse(id=req_id, ok=False, error=str(exc)).to_json_line())
    session.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
