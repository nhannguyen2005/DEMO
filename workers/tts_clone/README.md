# Isolated Zero-Shot Voice Clone Worker (`workers/tts_clone/`)

Môi trường Python 3.11 tách biệt khỏi PySide6 GUI để chạy nhái giọng trực tiếp từ file audio mẫu `.wav`/`.mp3` (5–30 giây) trên RTX 4050 (6 GB VRAM).

## Cài đặt nhanh qua `uv`

```powershell
# 1. Tạo venv Python 3.11 cô lập
uv sync --python 3.11 --project workers/tts_clone

# 2. Cài PyTorch CUDA (RTX 4050)
uv pip install --python workers/tts_clone/.venv/Scripts/python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3. Chọn 1 (hoặc nhiều) backend Zero-Shot tiếng Việt bạn muốn dùng:
uv pip install --python workers/tts_clone/.venv/Scripts/python.exe f5-tts
# hoặc: uv pip install --python workers/tts_clone/.venv/Scripts/python.exe vieneu-tts
# hoặc: uv pip install --python workers/tts_clone/.venv/Scripts/python.exe coqui-tts
```

