"""Isolated Zero-Shot voice cloning worker (.wav/.mp3 reference) communicating via NDJSON stdio."""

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
    if importlib.util.find_spec("f5_tts") is not None:
        found.append("f5_tts_vn")
    if importlib.util.find_spec("vieneu_tts") is not None or importlib.util.find_spec("vieneu") is not None:
        found.append("vieneu_tts")
    if importlib.util.find_spec("TTS") is not None:
        found.append("xtts_v2")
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


class ZeroShotWorkerSession:
    """Manages one active Zero-Shot TTS model at a time within 6 GB VRAM budget."""

    def __init__(self) -> None:
        self._backend_name: str = ""
        self._model: Any = None

    def unload(self) -> None:
        self._model = None
        self._backend_name = ""
        _clear_cuda_cache()

    def ping(self) -> dict[str, Any]:
        device, gpu_name, vram_mib = _detect_device()
        return {
            "worker": "tts_clone",
            "python": sys.version.split()[0],
            "device": device,
            "gpu_name": gpu_name,
            "vram_mib": vram_mib,
            "backends": _detect_backends(),
            "loaded_backend": self._backend_name,
        }

    def synthesize(self, req_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", "")).strip()
        ref_wav = Path(str(payload.get("reference_wav", "")))
        ref_text = str(payload.get("reference_text", "")).strip()
        backend = str(payload.get("backend", "f5_tts_vn") or "f5_tts_vn")
        output_wav = Path(str(payload.get("output_wav", "")))
        speed = float(payload.get("speed", 1.0))
        language = str(payload.get("language", "vi") or "vi")

        if not text:
            raise ValueError("Nội dung văn bản Zero-Shot TTS đang trống.")
        if not (0.5 <= speed <= 2.0):
            raise ValueError(f"speed phải nằm trong [0.5, 2.0] (nhận {speed}).")
        if not ref_wav.is_file():
            raise FileNotFoundError(f"Không tìm thấy file giọng mẫu tham chiếu: {ref_wav}")

        available = _detect_backends()
        if backend not in available:
            install_hints = {
                "f5_tts_vn": "uv pip install --python workers/tts_clone/.venv/Scripts/python.exe f5-tts",
                "vieneu_tts": "uv pip install --python workers/tts_clone/.venv/Scripts/python.exe vieneu-tts",
                "xtts_v2": "uv pip install --python workers/tts_clone/.venv/Scripts/python.exe coqui-tts",
            }
            hint = install_hints.get(backend, install_hints["f5_tts_vn"])
            raise RuntimeError(
                f"Backend Zero-Shot '{backend}' chưa được cài trong workers/tts_clone/.venv "
                f"(hiện có: {available or 'trống'}). Hãy cài PyTorch CUDA rồi chạy: {hint}"
            )

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        device, _, _ = _detect_device()
        _reset_peak_vram()
        t0 = time.perf_counter()

        if self._backend_name and self._backend_name != backend:
            self.unload()

        _emit(
            WorkerProgressEvent(
                id=req_id, percent=25, message=f"Đang nạp model Zero-Shot ({backend})..."
            ).to_json_line()
        )

        try:
            if backend == "f5_tts_vn":
                self._run_f5_tts(
                    text=text,
                    ref_wav=ref_wav,
                    ref_text=ref_text,
                    output_wav=output_wav,
                    speed=speed,
                    device=device,
                    req_id=req_id,
                )
            elif backend == "vieneu_tts":
                self._run_vieneu_tts(
                    text=text,
                    ref_wav=ref_wav,
                    ref_text=ref_text,
                    output_wav=output_wav,
                    device=device,
                    req_id=req_id,
                )
            elif backend == "xtts_v2":
                self._run_xtts_v2(
                    text=text,
                    ref_wav=ref_wav,
                    output_wav=output_wav,
                    language=language,
                    speed=speed,
                    device=device,
                    req_id=req_id,
                )
            else:
                raise ValueError(f"Backend Zero-Shot không được hỗ trợ: {backend}")
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                self.unload()
                raise RuntimeError(
                    "GPU RTX 4050 (6 GB VRAM) bị tràn bộ nhớ khi chạy Zero-Shot TTS. "
                    "Hệ thống đã tự giải phóng VRAM — hãy rút gọn độ dài đoạn thoại và thử lại."
                ) from exc
            raise

        if not output_wav.is_file() or output_wav.stat().st_size <= 44:
            raise RuntimeError("Zero-Shot worker không xuất ra file WAV hợp lệ.")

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
            "backend": backend,
        }

    def _run_f5_tts(
        self,
        *,
        text: str,
        ref_wav: Path,
        ref_text: str,
        output_wav: Path,
        speed: float,
        device: str,
        req_id: str,
    ) -> None:
        from f5_tts.api import F5TTS

        if self._model is None:
            self._model = F5TTS(device=device)
            self._backend_name = "f5_tts_vn"

        _emit(WorkerProgressEvent(id=req_id, percent=60, message="Đang tổng hợp F5-TTS...").to_json_line())
        self._model.infer(
            ref_file=str(ref_wav),
            ref_text=ref_text,
            gen_text=text,
            file_wave=str(output_wav),
            speed=speed,
        )

    def _run_vieneu_tts(
        self,
        *,
        text: str,
        ref_wav: Path,
        ref_text: str,
        output_wav: Path,
        device: str,
        req_id: str,
    ) -> None:
        import soundfile as sf

        if self._model is None:
            try:
                from vieneu_tts import VieNeuTTS  # type: ignore[import-not-found]
            except ImportError:
                from vieneu import Vieneu as VieNeuTTS  # type: ignore[import-not-found]
            self._model = VieNeuTTS(device=device)
            self._backend_name = "vieneu_tts"

        _emit(WorkerProgressEvent(id=req_id, percent=60, message="Đang tổng hợp VieNeu-TTS...").to_json_line())
        audio = self._model.infer(text=text, ref_audio=str(ref_wav), ref_text=ref_text or None)
        if isinstance(audio, tuple) and len(audio) == 2:
            wav_arr, sr = audio
            sf.write(str(output_wav), wav_arr, int(sr), subtype="PCM_16", format="WAV")
        else:
            sf.write(str(output_wav), audio, 24000, subtype="PCM_16", format="WAV")

    def _run_xtts_v2(
        self,
        *,
        text: str,
        ref_wav: Path,
        output_wav: Path,
        language: str,
        speed: float,
        device: str,
        req_id: str,
    ) -> None:
        from TTS.api import TTS

        if self._model is None:
            self._model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
            self._backend_name = "xtts_v2"

        _emit(WorkerProgressEvent(id=req_id, percent=60, message="Đang tổng hợp XTTS-v2...").to_json_line())
        self._model.tts_to_file(
            text=text,
            speaker_wav=str(ref_wav),
            language=language,
            file_path=str(output_wav),
            speed=speed,
        )


def main() -> int:
    session = ZeroShotWorkerSession()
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
            elif req.cmd == "synthesize":
                result = session.synthesize(req_id, req.payload)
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
                        id=req_id,
                        ok=False,
                        error=f"Lệnh không hỗ trợ trên Zero-Shot worker: {req.cmd}",
                    ).to_json_line()
                )
        except Exception as exc:
            _emit(WorkerResponse(id=req_id, ok=False, error=str(exc)).to_json_line())
    session.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

