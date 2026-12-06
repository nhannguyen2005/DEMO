# Isolated RVC Worker (`workers/rvc/`)

Môi trường Python 3.11 tách biệt hoàn toàn khỏi PySide6 GUI để chạy chuyển đổi giọng **RVC v2 (`.pth` + `.index`)** kết hợp **EdgeTTS** trên RTX 4050 (6 GB VRAM).

## Cài đặt nhanh qua `uv`

```powershell
# 1. Tạo venv Python 3.11 cô lập
uv sync --python 3.11 --project workers/rvc

# 2. Cài PyTorch CUDA (RTX 4050) + RVC inference engine vào đúng venv worker
uv pip install --python workers/rvc/.venv/Scripts/python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install --python workers/rvc/.venv/Scripts/python.exe rvc-python
```

