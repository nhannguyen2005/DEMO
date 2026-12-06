# Isolated `faster-whisper` Worker (`workers/whisper/`)

Worker Python 3.11 tách biệt cho căn chỉnh phụ đề tiếng Việt mức từng từ (tùy chọn — dùng khi nạp audio ngoài không có `WordBoundary`, tốn ~1–1.5 GB VRAM trên RTX 4050).

## Cài đặt nhanh qua `uv`

```powershell
uv sync --python 3.11 --project workers/whisper
uv pip install --python workers/whisper/.venv/Scripts/python.exe faster-whisper
```

