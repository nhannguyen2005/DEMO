# Audio Story Studio (MMO Truyện Audio Trung → Việt)

Ứng dụng Desktop **Python (PySide6)** phục vụ quy trình MMO sản xuất truyện audio từ truyện chữ tiếng Trung: dịch thuật & viết lại tránh bản quyền bằng **Gemini AI**, trau chuốt kịch bản & điều chỉnh nhịp đọc, tổng hợp giọng nói **TTS đa nguồn** (EdgeTTS, các API AI TTS phổ biến, và giọng clone cục bộ gồm Zero-Shot `.wav/.mp3` + RVC `.pth/.index`), đồng bộ **phụ đề SRT/ASS**, **biên tập video kéo thả** (nền, logo, watermark, chữ, BGM), **xem trước (Preview)** trước khi xuất, tăng tốc render **FFmpeg NVENC**, và **hàng đợi xử lý hàng loạt nhiều chương (Batch Queue)**.

## Tài liệu kế hoạch & Quy trình `dotplan`

Dự án áp dụng chuẩn **[dotplan v2](https://github.com/jamesondh/dotplan)** (đã cài đặt skill cục bộ tại [.agents/skills/dotplan/SKILL.md](.agents/skills/dotplan/SKILL.md)):

- **[AGENTS.md](AGENTS.md)**: Bản đồ mã nguồn, các quy tắc kỹ thuật sống còn (VRAM 6 GB, tách venv AI worker, tọa độ chuẩn hóa WYSIWYG, bảo vệ API key, thoát FFmpeg sạch) và bảng lệnh kiểm thử theo từng thư mục.
- **[CLAUDE.md](CLAUDE.md)**: File stub trỏ `@AGENTS.md` để đồng bộ cho mọi AI coding agent.
- **[docs/audio-story-studio/README.md](docs/audio-story-studio/README.md)**: **Tài liệu kế hoạch dự án đầy đủ** (Status, Today baseline, Thiết kế kiến trúc chi tiết từng phân hệ, Lược đồ dữ liệu, Giao diện kéo thả, và Lộ trình triển khai Pass 0 → Pass 8).

## Môi trường mục tiêu (Windows)

- **OS**: Windows 10/11 64-bit
- **Quản lý Python & gói**: `uv` (GUI chính dùng Python 3.12; các worker clone giọng local dùng môi trường cô lập Python 3.10/3.11)
- **GPU**: NVIDIA GPU hỗ trợ CUDA + NVENC (máy hiện tại: NVIDIA GeForce RTX 4050 Laptop GPU — 6 GB VRAM)
- **FFmpeg**: Bản full build có `libass`, `libx264`, `h264_nvenc`, `librubberband` (hiện có sẵn tại `D:\dowload\ffmpeg\bin\ffmpeg.exe`)

## Chạy nhanh & Kiểm thử

```powershell
# 1. Cài đặt môi trường Python 3.12 qua uv
uv sync --python 3.12

# 2. Mở ứng dụng Desktop PySide6
uv run python -m src.app.main

# 3. Chạy lint & bộ test tự động (không tốn API)
uv run ruff check src workers tests
uv run python -m pytest -v
```

## Trạng thái hiện tại

Đã hoàn thành **Pass 0 – Pass 6**: khung PySide6 & bảo mật `keyring`, Pipeline AI Gemini, Hệ thống TTS đa nguồn (`-14 LUFS`), Local Voice Clone Workers (`workers/rvc/`, `workers/tts_clone/`), Phụ đề tự động SRT/ASS (`src/subtitles/`, `workers/whisper/`), Bộ máy Video FFmpeg + NVENC & Quick Preview (`src/video/`), và **Trình biên tập Video kéo thả & Export Studio PySide6** (`src/ui/widgets/canvas_view.py`, `timeline_view.py`, `editor_workspace.py`, `preview_dialog.py`, `export_workspace.py`: Canvas kéo thả/resize 8 điểm neo + Safe Zone 16:9/9:16, Timeline 5 track có sóng âm & `QUndoStack` Undo/Redo, Quick Preview 15s chuẩn FFmpeg, và Tab Xuất Video NVENC/x264 kèm phụ đề `.srt`). Tiếp theo là **Pass 7 — Hàng đợi xử lý hàng loạt nhiều chương (Batch Queue + Template + SQLite Resume + GPU Lock)**. Xem bảng tiến độ chi tiết tại [docs/audio-story-studio/README.md](docs/audio-story-studio/README.md#1-status-trạng-thái-triển-khai).

