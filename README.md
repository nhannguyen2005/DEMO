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

**Cách 1 — Chạy 1-click trên Windows (Khuyên dùng):**
Nhấp đúp file **[run.bat](run.bat)** trong thư mục gốc `e:\Tool` (tự nhận diện `uv`, tự đồng bộ môi trường Python 3.12 nếu chưa có, rồi mở ngay giao diện Desktop PySide6).

**Cách 2 — Chạy qua PowerShell:**
```powershell
# 1. Cài đặt môi trường Python 3.12 qua uv
uv sync --python 3.12

# 2. Mở ứng dụng Desktop PySide6
uv run python -m src.app.main

# 3. Chạy lint & bộ test tự động (không tốn API)
uv run ruff check src workers tests
uv run python -m pytest -v
```

## Quy trình sử dụng nhanh hàng ngày (5 Tab)

1. **Cài đặt & API Keys**: Nhập 1 hoặc nhiều Gemini API Key (xoay vòng khi chạm hạn mức 429) và API key các dịch vụ TTS muốn dùng (mã hóa qua Windows Credential Locker). Kiểm tra đường dẫn FFmpeg và dung lượng Cache/Preview tạm tại tab Hệ thống.
2. **Tab 1 — Kịch bản AI**: Nhập file truyện Trung (`.txt`/`.docx`/`.epub`) hoặc dán trực tiếp → Dịch theo Glossary → Viết lại tránh bản quyền (Nhẹ/Trung bình/Sâu kèm Diff 3 cột) → Trau chuốt & tách đoạn `[pause]`.
3. **Tab 2 — Giọng đọc & Nhịp**: Chỉnh nhịp nghỉ từng đoạn, chọn EdgeTTS (miễn phí), Cloud TTS API, hoặc chọn file giọng clone có sẵn trên máy (**Zero-Shot `.wav/.mp3`** / **RVC `.pth/.index`**) → Tổng hợp `-14 LUFS` → Sinh phụ đề `.srt`/`.ass` tiếng Việt.
4. **Tab 3 — Edit Video**: Kéo thả video/ảnh nền, logo PNG, watermark, chữ tiêu đề, nhạc nền BGM (auto-ducking) lên Canvas `16:9` / `9:16` (8 điểm neo + Safe Zone + `Ctrl+Z/Y`) và Timeline 5 track → Bấm **Quick Preview 15s** kiểm tra WYSIWYG trước khi xuất.
5. **Tab 4 — Xuất Video**: Kiểm tra ước lượng dung lượng `.mp4` & thời gian render → Xuất bản tăng tốc `h264_nvenc` (tự fallback `libx264`) kèm file `.srt`.
6. **Tab 5 — Batch Queue**: Lưu dự án mẫu thành Template (không lưu API key) → Nạp cả thư mục chương hoặc tách 1 file lớn bằng Regex → Chạy hàng loạt qua đêm với SQLite WAL checkpoint (`Pause`/`Resume`/`Retry` đúng chặng lỗi, không tốn lại tiền API).

## Trạng thái hiện tại

**Hoàn tất toàn bộ lộ trình Pass 0 – Pass 8 (`100% DONE`)**: trọn vẹn 5 tab ứng dụng PySide6, bảo mật `keyring`, Pipeline AI Gemini, Hệ thống 13 TTS/Clone provider + cô lập worker Python 3.11 (`workers/rvc/`, `workers/tts_clone/`, `workers/whisper/`), Phụ đề SRT/ASS, Bộ máy Video FFmpeg NVENC + ước lượng dung lượng/ETA, Trình biên tập kéo thả WYSIWYG + Quick Preview 15s, Batch Queue SQLite WAL + Template, trình dọn cache/tệp tạm và launcher `run.bat`. Xem bảng kiểm chứng chi tiết tại [docs/audio-story-studio/README.md](docs/audio-story-studio/README.md#1-status-trạng-thái-triển-khai).

