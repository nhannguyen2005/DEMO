# Kế Hoạch Dự Án — Audio Story Studio (MMO Truyện Audio Trung → Việt)

> Tài liệu thiết kế & kế hoạch tổng thể theo chuẩn **dotplan v2** (4 phần: **Status**, **Today**, **Design**, **Passes**).
> Mọi thay đổi kiến trúc lớn, schema dữ liệu, hoặc mở rộng tính năng phải cập nhật đồng bộ tài liệu này và [AGENTS.md](../../AGENTS.md) trong cùng commit.

---

## Mục Lục

1. [Status (Trạng thái triển khai)](#1-status-trạng-thái-triển-khai)
2. [Today (Hiện trạng & Môi trường thực tế)](#2-today-hiện-trạng--môi-trường-thực-tế)
3. [Design (Kiến trúc & Đặc tả kỹ thuật đầy đủ)](#3-design-kiến-trúc--đặc-tả-kỹ-thuật-đầy-đủ)
   - [3.1 Tổng quan mục tiêu & Luồng nghiệp vụ MMO](#31-tổng-quan-mục-tiêu--luồng-nghiệp-vụ-mmo)
   - [3.2 Kiến trúc tổng thể & Lựa chọn công nghệ](#32-kiến-trúc-tổng-thể--lựa-chọn-công-nghệ)
   - [3.3 Cấu trúc thư mục dự án](#33-cấu-trúc-thư-mục-dự-án)
   - [3.4 Lược đồ dữ liệu cốt lõi (`project.json` & SQLite `queue.db`)](#34-lược-đồ-dữ-liệu-cốt-lõi-projectjson--sqlite-queuedb)
   - [3.5 Phân hệ AI Gemini: Dịch thuật, Viết lại tránh bản quyền, Trau chuốt & Điều chỉnh nhịp](#35-phân-hệ-ai-gemini-dịch-thuật-viết-lại-tránh-bản-quyền-trau-chuốt--điều-chỉnh-nhịp)
   - [3.6 Phân hệ TTS & Clone giọng cục bộ (Đa nguồn + Zero-Shot + RVC)](#36-phân-hệ-tts--clone-giọng-cục-bộ-đa-nguồn--zero-shot--rvc)
   - [3.7 Phân hệ Phụ đề tự động (SRT/ASS) đồng bộ giọng đọc](#37-phân-hệ-phụ-đề-tự-động-srtass-đồng-bộ-giọng-đọc)
   - [3.8 Trình biên tập Video kéo thả & Preview trước khi xuất (PySide6)](#38-trình-biên-tập-video-kéo-thả--preview-trước-khi-xuất-pyside6)
   - [3.9 Bộ máy Render Video FFmpeg + NVENC (16:9 & 9:16)](#39-bộ-máy-render-video-ffmpeg--nvenc-169--916)
   - [3.10 Hàng đợi xử lý hàng loạt nhiều chương (Batch Queue)](#310-hàng-đợi-xử-lý-hàng-loạt-nhiều-chương-batch-queue)
   - [3.11 Bảo mật API Key, Caching & Quản lý VRAM 6 GB](#311-bảo-mật-api-key-caching--quản-lý-vram-6-gb)
   - [3.12 Quy tắc bất biến & Quản trị rủi ro](#312-quy-tắc-bất-biến--quản-trị-rủi-ro)
4. [Passes (Lộ trình triển khai từng giai đoạn & Kiểm thử)](#4-passes-lộ-trình-triển-khai-từng-giai-đoạn--kiểm-thử)

---

## 1. Status (Trạng thái triển khai)

| Pass | Phân hệ | Mức độ khó đảo ngược | Trạng thái | Kiểm thử / Tiêu chí hoàn thành |
|---|---|---|---|---|
| **Plan** | Thiết lập `dotplan v2` & Kế hoạch tổng thể `.md` | Trung bình | `DONE` | Đã duyệt & commit khởi tạo (`d102f66`) |
| **Pass 0** | Khung dự án `uv` + PySide6 App Shell + Core Schema + Secrets | Cao (schema) | `DONE` | `ruff` xanh, `14 passed` (`tests/core/`, `tests/ui/`), phát hiện FFmpeg + RTX 4050 |
| **Pass 1** | Pipeline AI Gemini (Dịch Trung→Việt, Viết lại tránh bản quyền, Trau chuốt, Nhịp, Glossary) | Cao (API & schema) | `DONE` | `ruff` xanh, `28 passed` (`tests/ai/`, `tests/ui/test_script_workspace.py`) |
| **Pass 2** | Core TTS Engine + EdgeTTS + Audio Stitcher + Cache + All Cloud TTS API Adapters | Cao (contract) | `DONE` | `ruff` xanh, `36 passed` (`tests/tts/`, `tests/ui/test_voice_workspace.py`) |
| **Pass 3** | Local Voice Clone Workers (Zero-Shot `.wav/.mp3` & RVC `.pth/.index` + EdgeTTS) | Cao (CUDA/venv) | `DONE` | `ruff` xanh, `44 passed` (`tests/workers/`, `tests/tts/test_local_clone.py`, `GpuLock` & single-worker VRAM enforcement) |
| **Pass 4** | Phụ đề tự động (SRT/ASS) đồng bộ theo giọng đọc + Optional `faster-whisper` | Trung bình | `DONE` | `ruff` xanh, `72 passed` (golden tests dấu tiếng Việt UTF-8, ASS BGR/alpha, 16:9 & 9:16, Karaoke, Whisper stub) |
| **Pass 5** | Bộ máy Video FFmpeg + NVENC (16:9, 9:16, Watermark, Subtitles, Quick Preview) | Cao (WYSIWYG) | `DONE` | `ruff` xanh, `86 passed` (golden `filter_complex`, escape path Windows tiếng Việt, process cleanup, smoke test render thật 2s + PyAV) |
| **Pass 6** | Trình biên tập Video kéo thả PySide6 (Canvas + Timeline đa track + Preview Player) | Trung bình | `DONE` | `ruff` xanh, `88 passed` (`tests/ui/test_editor_and_export.py`: kéo thả tọa độ `[0..1]`, 8 điểm neo, 16:9 ↔ 9:16, Undo/Redo, Split/Zoom, Export `.mp4` + `.srt`) |
| **Pass 7** | Hàng đợi xử lý hàng loạt nhiều chương (Batch Queue + Template + Resume + GPU Lock) | Cao (SQLite state) | `DONE` | `ruff` xanh, `97 passed` (`tests/batch/`, `tests/ui/test_batch_workspace.py`: SQLite WAL crash recovery, Resume/Retry 0 lần gọi lại AI/TTS, xoay vòng nền, xuất thật 3 chương × 16:9 & 9:16, `max_gpu_workers=1`) |
| **Pass 8** | Hoàn thiện UX, Đóng gói chạy tiện lợi (`.bat` / launcher), Audit & Stress Test | Thấp | `DONE` | `ruff` xanh, `100 passed` (`tests/test_e2e_stress.py`: chương 15.000 chữ Trung, render thật 16:9 `1920x1080` & 9:16 `1080x1920` kiểm chứng `ffprobe`, dọn cache/preview tạm, ước lượng dung lượng/ETA, `run.bat`) |

---

## 2. Today (Hiện trạng & Môi trường thực tế)

Đã kiểm tra trực tiếp trên máy phát triển (`e:\Tool`, Windows 64-bit) vào ngày `2026-12-06`:

| Thành phần | Hiện trạng đo được | Ghi chú thiết kế |
|---|---|---|
| **Workspace** | `e:\Tool` (**Hoàn tất Pass 0 – Pass 8 — 100% DONE**: đủ 5 tab PySide6, AI Gemini, 13 TTS/Clone providers, SRT/ASS, FFmpeg NVENC, Editor kéo thả, Batch Queue SQLite WAL, Cache/Estimator, launcher `run.bat`) | Sẵn sàng sử dụng sản xuất MMO hàng ngày (`run.bat` hoặc `uv run python -m src.app.main`) |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` — **6141 MiB (~6 GB VRAM)**, Driver `610.78` | Hỗ trợ kiến trúc Ada Lovelace (`h264_nvenc`, `hevc_nvenc`, CUDA). **Giới hạn 6 GB VRAM** buộc phải khóa chạy tuần tự các model AI cục bộ |
| **FFmpeg** | `D:\dowload\ffmpeg\bin\ffmpeg.exe` (`2026-07-30-git-2ae2413488-full_build-www.gyan.dev`) | Đã biên dịch sẵn `--enable-libass`, `--enable-libx264`, `--enable-nvenc`, `--enable-libfreetype`, `--enable-libharfbuzz`, `--enable-librubberband`, `--enable-whisper` |
| **Python & Package Manager** | Có `uv.exe` (`C:\Users\Trong Nhan\.local\bin\uv.exe`) và hệ thống có Python 3.13 (`...\Python313\python.exe`) | Sẽ dùng `uv python install 3.12` cho App PySide6 chính, và `uv` venv riêng Python `3.10`/`3.11` cho các worker AI (`workers/rvc/`, `workers/tts_clone/`) để tránh xung đột `torch`/`numpy`/PySide6 |
| **Git** | `C:\Users\Trong Nhan\Git\cmd\git.exe` | Đã sẵn sàng dùng cho lịch sử commit chuẩn `dotplan` |

---

## 3. Design (Kiến trúc & Đặc tả kỹ thuật đầy đủ)

### 3.1 Tổng quan mục tiêu & Luồng nghiệp vụ MMO

Công cụ giải quyết trọn gói dây chuyền sản xuất truyện audio từ nguồn chữ tiếng Trung thành video hoàn chỉnh sẵn sàng đăng YouTube (16:9) hoặc TikTok/Shorts/Reels (9:16):

```mermaid
flowchart LR
    A["1. Nhập truyện Trung (.txt/.docx/.epub/Folder)"] --> B["2. Dịch thuật AI (Gemini + Glossary)"]
    B --> C["3. Viết lại tránh bản quyền (Gemini Rewrite)"]
    C --> D["4. Trau chuốt & Điều chỉnh nhịp (Segment + Pause)"]
    D --> E["5. Tổng hợp TTS / Clone giọng (EdgeTTS / API / Zero-Shot / RVC)"]
    E --> F["6. Tự động đồng bộ phụ đề (SRT / ASS)"]
    F --> G["7. Biên tập Video kéo thả & Watermark (Canvas + Timeline)"]
    G --> H["8. Xem trước Preview (Canvas + Quick FFmpeg 10s)"]
    H --> I["9. Xuất Video NVENC (16:9 / 9:16) hoặc Batch Queue"]
```

**Các yêu cầu chức năng cốt lõi đã chốt:**
1. **Ứng dụng Desktop Python thuần (`PySide6`)**: 1 ngôn ngữ chính (Python), không cần chạy song song trình duyệt hay Node.js, mở lên dùng ngay như phần mềm Windows.
2. **Dịch thuật & Xử lý kịch bản bằng Gemini AI (API key của người dùng)**:
   - Dịch Trung → Việt giữ văn phong truyện audio, hỗ trợ **Từ điển thuật ngữ/nhân vật (Glossary)** xuyên suốt bộ truyện.
   - **Viết lại kịch bản tránh bản quyền** theo nhiều cấp độ (Nhẹ / Trung bình / Sâu) kèm màn hình **So sánh đối chiếu (Diff)** để kiểm duyệt.
   - **Trau chuốt kịch bản & Điều chỉnh nhịp**: chuẩn hóa văn nói (đọc số, đơn vị, lọc câu lủng củng), chèn thẻ ngắt nghỉ (`[pause:0.6s]`), chỉnh tốc độ/cao độ theo từng đoạn.
3. **Hệ thống TTS & Clone giọng toàn diện**:
   - **Miễn phí tích hợp sẵn**: `EdgeTTS` (`vi-VN-HoaiMyNeural`, `vi-VN-NamMinhNeural`, kèm `WordBoundary` timestamp).
   - **Tất cả dịch vụ AI TTS dùng API key** (qua kiến trúc adapter cắm-rút):
     - Gemini TTS / Google Cloud TTS
     - ElevenLabs
     - OpenAI TTS (`gpt-4o-mini-tts`, `tts-1`, `tts-1-hd`, hỗ trợ custom Base URL)
     - TTS tiếng Việt chuyên dụng: **Vbee**, **FPT.AI**, **Viettel AI**
     - **Fish Audio** & **MiniMax Audio**
   - **Giọng Clone đã có sẵn trên máy (Cả 2 chế độ)**:
     - **Zero-Shot Reference Audio** (chọn file `.wav`/`.mp3` dài 5–30s trên máy → AI local đọc trực tiếp theo chất giọng đó).
     - **RVC Model** (chọn file `.pth` + `.index` tùy chọn trên máy → EdgeTTS đọc chuẩn thanh điệu tiếng Việt rồi RVC chuyển âm sắc trên GPU RTX 4050).
     - Kèm tùy chọn nạp trực tiếp file audio giọng đọc đã có sẵn nếu cần.
4. **Phụ đề tự động (SRT/ASS)** đồng bộ chính xác theo giọng đọc, hỗ trợ font tiếng Việt đầy đủ dấu, viền/bóng/nền rõ nét.
5. **Biên tập video kéo thả + Logo/Watermark + Xem trước (Preview)**:
   - Kéo thả video nền / ảnh nền / logo PNG / watermark / nhạc nền BGM / chữ tiêu đề trực tiếp lên Canvas & Timeline đa track.
   - Hỗ trợ cả **16:9 (YouTube 1920x1080)** và **9:16 (TikTok/Shorts/Reels 1080x1920)** kèm khung vùng an toàn (Safe Zone).
   - **Preview kép**: xem tương tác thời gian thực trên Canvas + nút **Render Quick Preview 10–15s** qua đúng pipeline FFmpeg NVENC để đảm bảo nhìn sao xuất vậy (WYSIWYG 100%).
6. **Hàng đợi xử lý hàng loạt (Batch Queue)**: nạp cả thư mục nhiều chương, chạy tự động theo Template dự án, lưu checkpoint từng chặng vào SQLite, lỗi chặng nào chạy lại đúng chặng đó không tốn lại tiền API.

---

### 3.2 Kiến trúc tổng thể & Lựa chọn công nghệ

Áp dụng mô hình **Modular Monolith + Isolated AI Subprocess Workers** để vừa giữ sự gọn nhẹ của Python thuần, vừa tránh hoàn toàn xung đột thư viện AI và giới hạn 6 GB VRAM:

```mermaid
flowchart TB
    subgraph GUI["Tiến trình chính: PySide6 Desktop App (uv Python 3.12)"]
        UI["UI Layer (PySide6 QMainWindow, QGraphicsView Canvas & Timeline, QtMultimedia)"]
        CTRL["Application Services & Qt Worker Pool (QThreadPool / QProcess)"]
        CORE["Core Domain (Pydantic Project Schema, SQLite Queue, Keyring Secrets, Cache)"]
        AI["Gemini Pipeline (google-genai SDK, Key Pool, Chunker, Glossary)"]
        TTS["TTS Router (EdgeTTS + Cloud API Adapters + Audio Stitcher)"]
        SUB["Subtitle Engine (Timing Collector + ASS/SRT Builder)"]
        VID["Video Engine (Normalized Coords + FFmpeg Filtergraph Builder)"]
    end

    subgraph WORKERS["Tiến trình con cô lập (GPU Mutex: max_gpu_workers = 1)"]
        W1["workers/tts_clone (uv Python 3.11 + PyTorch CUDA: F5-TTS-VN / VieNeu-TTS / XTTS-v2)"]
        W2["workers/rvc (uv Python 3.10/3.11 + PyTorch CUDA: RVC RMVPE .pth/.index)"]
        W3["workers/whisper (Optional faster-whisper CTranslate2 aligner)"]
        FF["FFmpeg Process (D:/dowload/ffmpeg/bin/ffmpeg.exe — h264_nvenc / libx264)"]
    end

    UI --> CTRL
    CTRL --> CORE
    CTRL --> AI
    CTRL --> TTS
    CTRL --> SUB
    CTRL --> VID
    TTS -->|"JSON-over-stdio"| W1
    TTS -->|"JSON-over-stdio"| W2
    SUB -->|"JSON-over-stdio"| W3
    VID -->|"Filtergraph CLI + -progress pipe:1"| FF
```

**Bảng lựa chọn thư viện chuẩn (đã cân nhắc kỹ cho Windows + PySide6 + RTX 4050):**

| Lớp | Công nghệ chọn | Lý do chọn & Phương án đã loại bỏ |
|---|---|---|
| **Quản lý Python/Env** | `uv` (`pyproject.toml` + `uv.lock`) | Cài nhanh, quản lý song song Python 3.12 (GUI) và 3.10/3.11 (AI workers). *Loại bỏ:* `conda` (nặng, chậm, chưa cài sẵn). |
| **Desktop GUI** | **PySide6** (Qt 6 chính chủ LGPL) + `qdarktheme`/QSS tùy biến | Bản quyền thương mại thân thiện hơn PyQt6 (GPL), có `QGraphicsView`/`QGraphicsScene` mạnh cho kéo thả Canvas/Timeline, `QUndoStack`, `QMediaPlayer`. |
| **Schema & Validation** | **Pydantic v2** | Validate chặt `project.json`, dễ nâng cấp version schema, sinh JSON sạch. |
| **Gemini SDK** | **`google-genai`** (SDK chính thức mới) | Hỗ trợ đầy đủ Gemini 2.5/3, Structured Outputs, và cả Gemini TTS; thay thế `google-generativeai` đã cũ. |
| **HTTP Client** | **`httpx`** (async/sync, timeout, retry) | Dùng chung cho ElevenLabs, OpenAI, Vbee, FPT.AI, Viettel AI, Fish Audio, MiniMax. |
| **Free TTS** | **`edge-tts`** | Miễn phí, giọng Việt `HoaiMyNeural`/`NamMinhNeural` tự nhiên, trả về `WordBoundary`/`SentenceBoundary`. |
| **Zero-Shot Clone Local** | Pluggable worker (`workers/tts_clone/`): ưu tiên **F5-TTS Vietnamese / VieNeu-TTS**, dự phòng **XTTS-v2** | Tiếng Việt thanh điệu rất khó; kiến trúc worker plugin cho phép người dùng chọn engine tiếng Việt tốt nhất mà không đụng code GUI. |
| **RVC Local** | Isolated worker (`workers/rvc/`): **RVC v2 + RMVPE** | Kết hợp EdgeTTS (đọc đúng 100% chữ Việt) + RVC đổi chất giọng theo file `.pth`/`.index`, chạy rất nhanh trên RTX 4050 (~1.5–2 GB VRAM). |
| **Audio Processing** | **FFmpeg** + `soundfile` / `numpy` | Dùng `numpy` vẽ waveform siêu nhanh; dùng FFmpeg ghép đoạn, chèn silence, `loudnorm` (-14 LUFS), và auto-ducking BGM. *Loại bỏ:* `pydub` phụ thuộc `audioop` bị xóa trên Python 3.13. |
| **Video Decoding (Canvas)** | **PyAV (`av`)** hoặc `opencv-python-headless` cho frame preview + **FFmpeg** cho render | PyAV seek frame chính xác theo timestamp (ms) để vẽ trực tiếp lên `QGraphicsScene` mà không giật UI. |
| **Subtitles** | Tự sinh **SRT/ASS** (`pysubs2` hoặc formatter nội bộ) + tùy chọn **`faster-whisper`** | `libass` có sẵn trong FFmpeg trên máy → render phụ đề tiếng Việt cực sắc nét. |
| **Queue & Persistence** | **SQLite (`sqlite3` + WAL mode)** | Không cần server DB, chống mất dữ liệu khi tắt máy đột ngột giữa batch qua đêm. |
| **Secrets** | **`keyring`** (Windows Credential Manager / DPAPI) | Bảo mật API key chuẩn hệ điều hành, tuyệt đối không lưu plain-text trong file project. |
| **Testing & Lint** | `pytest`, `pytest-qt`, `ruff`, `pyright` | Kiểm thử tự động nhanh, không tốn tiền gọi API thật. |

---

### 3.3 Cấu trúc thư mục dự án

```text
e:\Tool\
├── AGENTS.md                        # Dotplan v2: Bản đồ repo, quy tắc sống còn, bảng lệnh kiểm tra
├── CLAUDE.md                        # Stub "@AGENTS.md"
├── README.md                        # Tổng quan & hướng dẫn cài đặt
├── pyproject.toml                   # Cấu hình uv, dependencies cho PySide6 app chính (Python 3.12)
├── .gitignore
├── .agents/
│   └── skills/dotplan/              # Skill dotplan v2 đã cài từ jamesondh/dotplan
├── docs/
│   └── audio-story-studio/
│       └── README.md                # Tài liệu kế hoạch dự án này (Status / Today / Design / Passes)
├── src/
│   ├── app/
│   │   ├── main.py                  # Điểm khởi chạy ứng dụng Desktop
│   │   ├── container.py             # Dependency Injection (Services, Queue, Config, GPU Lock)
│   │   └── theme.qss                # Giao diện Dark Studio hiện đại cho MMO editor
│   ├── core/
│   │   ├── models.py                # Pydantic schemas: Project, Chapter, Segment, Timeline, Overlay, ExportPreset
│   │   ├── config.py                # Đường dẫn FFmpeg, thư mục project/cache, cài đặt mặc định
│   │   ├── secrets.py               # Quản lý API Key qua Windows keyring + masking log
│   │   ├── project_store.py         # Đọc/ghi project.json (atomic write + migration)
│   │   ├── cache.py                 # Content-addressed cache (SHA-256) cho AI & TTS segments
│   │   └── logging_setup.py         # Structured logging (ẩn API key)
│   ├── ai/
│   │   ├── key_pool.py              # Xoay vòng nhiều Gemini API key + Exponential Backoff khi gặp 429
│   │   ├── gemini_client.py         # Wrapper google-genai (streaming, retry, token usage tracking)
│   │   ├── chunker.py               # Tách chương dài có ngữ cảnh trượt (sliding window context)
│   │   ├── glossary.py              # Từ điển tên nhân vật / danh xưng / thuật ngữ theo bộ truyện
│   │   ├── prompts.py               # Bộ Prompt chuẩn: Dịch, Viết lại tránh bản quyền (3 cấp), Trau chuốt
│   │   ├── pacing.py                # Parser thẻ nhịp [pause:0.8s], chia đoạn thoại, chuẩn hóa số/ngày
│   │   └── pipeline.py              # Điều phối 3 bước AI + tạo dữ liệu so sánh Diff
│   ├── tts/
│   │   ├── base.py                  # Protocol TTSProvider, VoiceInfo, SynthesisRequest/Result
│   │   ├── registry.py              # Đăng ký & khởi tạo động tất cả TTS provider
│   │   ├── stitcher.py              # Ghép audio từng đoạn + chèn khoảng lặng nhịp + đo duration + LUFS -14
│   │   ├── providers/
│   │   │   ├── edge_tts_provider.py # EdgeTTS + trích xuất WordBoundary
│   │   │   ├── gemini_tts.py        # Gemini TTS & Google Cloud TTS
│   │   │   ├── elevenlabs_tts.py    # ElevenLabs API
│   │   │   ├── openai_tts.py        # OpenAI TTS + Custom OpenAI-compatible URL
│   │   │   ├── vbee_tts.py          # Vbee TTS API
│   │   │   ├── fpt_tts.py           # FPT.AI TTS (xử lý async polling link)
│   │   │   ├── viettel_tts.py       # Viettel AI TTS API
│   │   │   ├── fish_audio_tts.py    # Fish Audio API
│   │   │   ├── minimax_tts.py       # MiniMax Audio API
│   │   │   ├── local_zeroshot.py    # Bridge gọi workers/tts_clone (file .wav/.mp3 mẫu)
│   │   │   ├── local_rvc.py         # Bridge EdgeTTS -> workers/rvc (file .pth/.index)
│   │   │   └── local_import.py      # Nạp trực tiếp file audio giọng đọc có sẵn
│   ├── subtitles/
│   │   ├── models.py                # SubtitleCue, WordTiming, SubtitleStyle
│   │   ├── aligner.py               # Thu thập timing từ EdgeTTS/Segment hoặc gọi faster-whisper
│   │   ├── formatter.py             # Chia dòng tối ưu đọc nhanh + xuất .srt và .ass tiếng Việt
│   ├── video/
│   │   ├── ffmpeg_locator.py        # Tự tìm ffmpeg/ffprobe (config -> PATH -> D:\dowload\ffmpeg\bin)
│   │   ├── prober.py                # Đọc metadata (duration, width, height, fps, codec) bằng ffprobe
│   │   ├── coords.py                # Hàm quy đổi duy nhất: Normalized [0..1] <-> Pixel (WYSIWYG)
│   │   ├── filtergraph.py           # Pure function tạo lệnh FFmpeg filter_complex (dễ unit test)
│   │   ├── encoder.py               # Chạy FFmpeg (h264_nvenc / fallback libx264), đọc tiến độ, hủy sạch
│   │   └── preview.py               # Frame grabber (PyAV) + Render Quick Preview 10–15s bằng NVENC
│   ├── batch/
│   │   ├── db.py                    # SQLite queue.db (WAL mode, stage checkpoints)
│   │   ├── gpu_lock.py              # Khóa tài nguyên GPU toàn cục (max_gpu_workers = 1)
│   │   ├── template.py              # Lưu/áp dụng Project Template cho chạy hàng loạt
│   │   └── runner.py                # Bộ chạy Batch Queue có Pause/Resume/Retry từ đúng chặng lỗi
│   └── ui/
│       ├── main_window.py           # Cửa sổ chính theo luồng 5 tab công việc + thanh trạng thái GPU/FFmpeg
│       ├── widgets/
│       │   ├── script_workspace.py  # Tab 1: Nhập Trung, Dịch, Viết lại, Diff 3 cột, Glossary
│       │   ├── voice_workspace.py   # Tab 2: Danh sách đoạn thoại, chỉnh nhịp/pause, chọn TTS/Clone, nghe thử
│       │   ├── editor_workspace.py  # Tab 3: Media Bin + Drag-and-Drop Canvas + Inspector + Timeline
│       │   ├── canvas_view.py       # QGraphicsView: Video frame + kéo thả/resize Logo, Watermark, Text, Safe Zone
│       │   ├── timeline_view.py     # QGraphicsView: Multi-track Timeline (Video, Overlay, Voice, BGM, Sub) + QUndoStack
│       │   ├── preview_dialog.py    # Trình phát xem trước bản Quick Preview FFmpeg trước khi xuất
│       │   ├── export_workspace.py  # Tab 4: Chọn preset 16:9 / 9:16, NVENC, tiến độ render
│       │   ├── batch_workspace.py   # Tab 5: Nạp thư mục chương, bảng trạng thái từng chặng, Pause/Resume
│       │   └── settings_dialog.py   # Quản lý API keys (ẩn), kiểm tra kết nối, cài đường dẫn FFmpeg & Workers
├── workers/                         # Cô lập hoàn toàn dependency PyTorch/CUDA khỏi GUI
│   ├── protocol.py                  # Hợp đồng JSON-over-stdio dùng chung
│   ├── tts_clone/                   # uv venv Python 3.11 riêng cho Zero-Shot TTS (.wav/.mp3)
│   │   ├── pyproject.toml
│   │   └── worker.py
│   ├── rvc/                         # uv venv Python 3.10/3.11 riêng cho RVC (.pth/.index)
│   │   ├── pyproject.toml
│   │   └── worker.py
│   └── whisper/                     # uv venv tùy chọn cho faster-whisper alignment
│       ├── pyproject.toml
│       └── worker.py
└── tests/
    ├── core/
    ├── ai/
    ├── tts/
    ├── subtitles/
    ├── video/
    ├── batch/
    ├── workers/
    └── ui/
```

---

### 3.4 Lược đồ dữ liệu cốt lõi (`project.json` & SQLite `queue.db`)

> **Quyết định khó đảo ngược (Hard-to-reverse):** Cấu trúc `project.json` và `queue.db` là xương sống kết nối tất cả các phân hệ. Mọi file project đều mang `schema_version` để hỗ trợ migrate an toàn về sau.

#### A. Cấu trúc thư mục 1 Project trên đĩa
```text
projects/<story_slug>/
├── project.json          # Toàn bộ cấu hình dự án, kịch bản, segments, timeline, overlays, subtitle style
├── glossary.json         # Từ điển nhân vật/thuật ngữ dùng chung cho cả bộ truyện
├── assets/               # Bản sao hoặc đường dẫn tới video nền, logo PNG, watermark, BGM
├── cache/
│   ├── ai/               # Cache kết quả dịch/viết lại theo hash prompt + nguồn
│   └── tts/              # File .wav từng đoạn được đặt tên theo <sha256>.wav + timings.json
├── work/
│   ├── narration.wav     # Audio giọng đọc đã ghép nhịp + chuẩn hóa -14 LUFS
│   ├── subtitles.srt
│   └── subtitles.ass
└── exports/
    ├── preview_clip.mp4  # File Quick Preview 10–15s
    └── final_ch01_16x9.mp4
```

#### B. Lược đồ `project.json` (rút gọn các trường chính)
```json
{
  "schema_version": 1,
  "project_id": "uuid-v4",
  "name": "Tien Nghich - Chuong 01",
  "aspect_ratio": "16:9",
  "resolution": { "width": 1920, "height": 1080, "fps": 30 },
  "source": {
    "chinese_text": "...",
    "translated_text": "...",
    "rewritten_text": "...",
    "polished_text": "..."
  },
  "ai_config": {
    "model": "gemini-2.5-flash",
    "rewrite_level": "medium",
    "storytelling_style": "kể chuyện đêm khuya truyền cảm",
    "glossary_path": "glossary.json"
  },
  "segments": [
    {
      "id": "seg_0001",
      "order": 0,
      "text": "Đêm khuya thanh vắng, gió lạnh thổi qua đỉnh núi.",
      "pause_before_ms": 0,
      "pause_after_ms": 650,
      "rate_percent": 0,
      "pitch_semitones": 0.0,
      "voice_override": null,
      "cache_key": "sha256...",
      "audio_path": "cache/tts/sha256.wav",
      "duration_ms": 3420
    }
  ],
  "tts_config": {
    "provider": "local_rvc",
    "base_voice_id": "vi-VN-NamMinhNeural",
    "api_voice_id": "",
    "clone_mode": "rvc",
    "reference_audio_path": "",
    "rvc_model_path": "D:/Voices/giong_ke_chuyen.pth",
    "rvc_index_path": "D:/Voices/giong_ke_chuyen.index",
    "rvc_pitch_shift": 0,
    "rvc_index_rate": 0.5,
    "target_lufs": -14.0
  },
  "subtitle_config": {
    "enabled": true,
    "source": "auto_timing",
    "font_family": "Be Vietnam Pro",
    "font_size_ratio": 0.048,
    "primary_color": "#FFFFFF",
    "outline_color": "#000000",
    "outline_width": 3,
    "bg_box_opacity": 0.45,
    "position_y_ratio": 0.86,
    "max_chars_per_line": 42,
    "cues": []
  },
  "timeline": {
    "duration_ms": 485000,
    "video_clips": [
      {
        "id": "vid_01",
        "source_path": "assets/bg_rain_forest.mp4",
        "start_ms": 0,
        "end_ms": 485000,
        "trim_in_ms": 0,
        "trim_out_ms": 60000,
        "loop_to_fill": true,
        "fit_mode": "cover",
        "ken_burns": false
      }
    ],
    "overlays": [
      {
        "id": "ov_logo_01",
        "kind": "image",
        "source_path": "assets/channel_logo.png",
        "start_ms": 0,
        "end_ms": 485000,
        "pin_full_duration": true,
        "x": 0.84,
        "y": 0.04,
        "w": 0.12,
        "h": 0.12,
        "opacity": 0.85,
        "rotation_deg": 0.0,
        "z_index": 10
      }
    ],
    "bgm_clips": [
      {
        "id": "bgm_01",
        "source_path": "assets/guzheng_ambient.mp3",
        "start_ms": 0,
        "end_ms": 485000,
        "loop_to_fill": true,
        "volume": 0.18,
        "fade_in_ms": 2000,
        "fade_out_ms": 3000,
        "auto_ducking": true
      }
    ]
  }
}
```
> **Lưu ý quan trọng:** Toàn bộ tọa độ `x, y, w, h` của `overlays` và `font_size_ratio`, `position_y_ratio` của phụ đề đều là **tỷ lệ chuẩn hóa `[0.0 .. 1.0]`** so với khung hình Canvas → đổi giữa Preview 720p và Export 1080p hay chuyển 16:9 ↔ 9:16 không bị lệch vị trí.

#### C. Lược đồ SQLite cho Batch Queue (`data/queue.db`)
```sql
CREATE TABLE batch_jobs (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    template_path   TEXT NOT NULL,
    status          TEXT NOT NULL, -- PENDING, RUNNING, PAUSED, COMPLETED, FAILED
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE batch_items (
    id              TEXT PRIMARY KEY,
    job_id          TEXT NOT NULL REFERENCES batch_jobs(id) ON DELETE CASCADE,
    chapter_index   INTEGER NOT NULL,
    chapter_title   TEXT NOT NULL,
    source_path     TEXT NOT NULL,
    project_dir     TEXT NOT NULL,
    stage           TEXT NOT NULL, -- IMPORTED -> TRANSLATED -> REWRITTEN -> POLISHED -> TTS_DONE -> SUB_DONE -> RENDERED
    status          TEXT NOT NULL, -- PENDING, RUNNING, DONE, FAILED, SKIPPED
    retry_count     INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT,
    output_video    TEXT,
    updated_at      TEXT NOT NULL
);
```

---

### 3.5 Phân hệ AI Gemini: Dịch thuật, Viết lại tránh bản quyền, Trau chuốt & Điều chỉnh nhịp

Sử dụng SDK chính thức `google-genai` với **Multi-Key Pool** (cho phép nhập nhiều Gemini API key để tự động xoay vòng + exponential backoff khi chạm giới hạn RPM/TPM).

#### 3 bước xử lý AI tách bạch (có thể chạy tự động liên hoàn hoặc chạy lẻ từng bước để sửa tay):

1. **Bước 1 — Dịch thuật Trung → Việt (Translation Pass)**:
   - **Tiền xử lý nguồn Trung**: Tự động dọn rác web truyện Trung (`求收藏`, `求推荐`, `本章完`, đường link web, ký tự rác full-width).
   - **Chia đoạn thông minh (Smart Chunker)**: Chia chương dài theo ranh giới đoạn văn (~2.000–3.000 ký tự Trung/chunk), truyền kèm **300 ký tự cuối của chunk trước** (chỉ làm ngữ cảnh, không dịch lại) + **bảng Glossary nhân vật/thuật ngữ** để giữ nhất quán 100% đại từ xưng hô (hắn/nàng/ta/ngươi/lão phu/tiểu tử...).
   - **Tự động đề xuất Glossary**: Sau khi dịch, AI trả về JSON danh sách tên riêng/cảnh giới mới phát hiện để người dùng bấm "Lưu vào Từ điển bộ truyện".

2. **Bước 2 — Viết lại kịch bản tránh bản quyền (Anti-Copyright Rewrite Pass)**:
   - Mục tiêu MMO: tránh trùng lặp câu chữ gốc (tránh quét bản quyền nội dung dịch sẵn trên YouTube/TikTok) đồng thời tăng độ cuốn khi nghe audio.
   - **3 mức độ tùy chọn**:
     - `Nhẹ (Light)`: Giữ sát cốt truyện & lời thoại, đảo cấu trúc câu, thay từ đồng nghĩa, bỏ lối dịch Hán-Việt cứng.
     - `Trung bình (Medium — Khuyên dùng)`: Viết lại mạch kể chuyện tự nhiên như người dẫn truyện audio chuyên nghiệp, rút gọn mô tả rườm rà, tăng điểm nhấn cảm xúc.
     - `Sâu (Deep / Review-Storytelling)`: Chuyển thể thành kịch bản kể chuyện tóm lược/diễn cảm độc đáo (phù hợp kênh review truyện, Shorts/TikTok).
   - **Bảo toàn sự kiện & tên riêng**: Prompt ép giữ đúng danh sách tên nhân vật trong Glossary, không bịa tình tiết sai mạch truyện.

3. **Bước 3 — Trau chuốt văn nói & Điều chỉnh nhịp đọc (Audio Polish & Pacing Pass)**:
   - Chuyển văn đọc bằng mắt thành **văn nghe bằng tai**:
     - Chuyển số, ngày tháng, đơn vị, viết tắt sang chữ tiếng Việt dễ đọc (`1500` → `một nghìn năm trăm`, `TP.HCM` → `thành phố Hồ Chí Minh`).
     - Tách câu quá dài (> 35 từ) để giọng TTS lấy hơi tự nhiên, không bị hụt hơi hay đọc liền mạch khó nghe.
     - Tự động gắn thẻ nhịp nghỉ có cấu trúc vào kịch bản:
       - `[pause:0.4s]` (ngắt nhịp câu ngắn / chuyển ý)
       - `[pause:0.8s]` (chuyển đoạn / tạo cao trào)
       - `[pause:1.5s]` (chuyển cảnh / kết hồi)
   - **Trình chỉnh sửa phân đoạn (Segment Pacing Editor)**:
     - Kịch bản sau bước 3 được parse tự động thành danh sách `Segment` trực quan.
     - Người dùng có thể chỉnh trực tiếp từng đoạn: sửa chữ, chỉnh `pause_after_ms` bằng thanh trượt (0–3000ms), chỉnh tốc độ riêng (`-25%..+25%`), đánh dấu đoạn cao trào, bấm **Nghe thử 1 đoạn** mà chỉ render lại duy nhất đoạn đó.
   - **So sánh đối chiếu 3 cột (Diff View)**: Cho phép bật chế độ xem song song `Bản Trung gốc | Bản Dịch thô | Kịch bản Hoàn thiện (Highlight khác biệt)`.

---

### 3.6 Phân hệ TTS & Clone giọng cục bộ (Đa nguồn + Zero-Shot + RVC)

Mọi nguồn giọng đọc đều triển khai chung một giao diện `TTSProvider`:
```python
class TTSProvider(Protocol):
    id: str
    display_name: str
    supports_word_timings: bool
    requires_gpu: bool

    def list_voices(self) -> list[VoiceInfo]: ...
    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult: ...
```

#### Ma trận đầy đủ các nguồn TTS & Clone giọng được hỗ trợ

| Nhóm | Provider | Cấu hình / Đầu vào | Đặc điểm kỹ thuật & Lưu ý triển khai |
|---|---|---|---|
| **Built-in Free** | **EdgeTTS** | Không cần API key | Giọng Việt `vi-VN-HoaiMyNeural`, `vi-VN-NamMinhNeural`. Hỗ trợ `rate`/`pitch`/`volume` và xuất native `WordBoundary` timestamp cực chuẩn cho phụ đề. |
| **Cloud AI API** | **Gemini TTS** | Gemini API Key | Dùng `google-genai` (`gemini-2.5-flash-preview-tts` / `pro`), hỗ trợ điều khiển cảm xúc kể chuyện qua prompt. |
| **Cloud AI API** | **Google Cloud TTS** | API Key / JSON | Giọng Neural2 / WaveNet / Chirp3-HD `vi-VN`, ổn định cho chạy batch dài. |
| **Cloud AI API** | **ElevenLabs** | API Key + Voice ID | Model `eleven_multilingual_v2` / `eleven_flash_v2_5`, chỉnh `stability`, `similarity_boost`, `style`; hỗ trợ `/with-timestamps` để lấy căn chỉnh phụ đề. |
| **Cloud AI API** | **OpenAI TTS** | API Key (+ Base URL) | Hỗ trợ `gpt-4o-mini-tts` (kèm trường `instructions` định hướng giọng kể), `tts-1`, `tts-1-hd`, và endpoint tương thích OpenAI. |
| **Cloud VN API** | **Vbee TTS** | App ID + Bearer Token | Chuyên giọng đọc truyện tiếng Việt tự nhiên, xử lý polling/callback URL hoặc sync API theo gói. |
| **Cloud VN API** | **FPT.AI TTS** | API Key (`api_key`) | Hỗ trợ `banmai`, `leminh`, `thuminh`, `myan`, `giahuy`... **Lưu ý trap:** FPT.AI trả về URL async (chưa sẵn sàng ngay), adapter phải có logic retry-poll `HEAD`/`GET` với backoff trước khi tải file! |
| **Cloud VN API** | **Viettel AI TTS** | Token | Giọng 3 miền Bắc/Trung/Nam, trả binary audio trực tiếp, kiểm soát giới hạn ký tự mỗi request. |
| **Cloud Clone API** | **Fish Audio** | API Key + Reference ID | Hỗ trợ model giọng cộng đồng và giọng clone lưu sẵn trên Fish Audio. |
| **Cloud Clone API** | **MiniMax Audio** | API Key + Group ID | Model Speech-02 HD/Turbo, hỗ trợ điều khiển tốc độ, cảm xúc, cao độ. |
| **Local Clone A** | **Zero-Shot Voice Clone** | **Chọn file `.wav` / `.mp3` có sẵn trên máy** (5–30 giây) | Chạy trong worker cô lập `workers/tts_clone/` (Python 3.11 + CUDA trên RTX 4050). Hỗ trợ chọn backend: **F5-TTS (Vietnamese checkpoint)** / **VieNeu-TTS** / **XTTS-v2**. Tự động tiền xử lý file mẫu (convert mono 24kHz WAV, lọc khoảng lặng đầu/cuối, kiểm tra độ dài 5–30s). |
| **Local Clone B** | **RVC + EdgeTTS** | **Chọn file `.pth` + `.index` (tùy chọn) có sẵn trên máy** | **Quy trình 2 bước tối ưu cho MMO tiếng Việt:** (1) EdgeTTS đọc kịch bản tiếng Việt cực chuẩn thanh điệu + xuất `WordBoundary`; (2) `workers/rvc/` chạy RVC v2 (RMVPE trên RTX 4050) chuyển đổi chất giọng sang model `.pth`/`.index` với tham số `f0_up_key` (chỉnh tông nam/nữ `-12..+12`), `index_rate`, `protect`. |
| **Local Utility** | **Import Audio có sẵn** | Chọn file `.wav` / `.mp3` đã render sẵn | Cho phép nạp thẳng audio ngoài vào Timeline để tạo phụ đề (qua `faster-whisper`) và ghép video. |

#### Bộ ghép âm & Mastering (`src/tts/stitcher.py`)
- Mỗi `Segment` được cache theo `sha256(text + provider + voice_id + rate + pitch + clone_file_mtime_size + sample_rate)`.
- Chuẩn hóa toàn bộ file đoạn về cùng định dạng trung gian: **PCM WAV 48kHz, Mono (hoặc Stereo), 16-bit** trước khi nối để tránh lỗi lệch sample rate (EdgeTTS 24kHz vs RVC 40kHz/48kHz vs FPT 16kHz).
- Chèn chính xác khoảng lặng `pause_before_ms` và `pause_after_ms` giữa các đoạn, đồng thời ghi nhận mảng mốc thời gian tuyệt đối `[start_ms, end_ms]` cho từng đoạn.
- Áp dụng bộ lọc chuẩn hóa âm lượng **EBU R128 (`loudnorm=I=-14:TP=-1.5:LRA=11`)** để âm thanh đạt chuẩn YouTube/TikTok không bị quá nhỏ hay rè.

---

### 3.7 Phân hệ Phụ đề tự động (SRT/ASS) đồng bộ giọng đọc

Thiết kế 2 tầng căn chỉnh thời gian để **mọi provider TTS đều có phụ đề chính xác**:
1. **Tầng 1 — Timing trực tiếp (0 GB VRAM, tức thì)**:
   - Với **EdgeTTS** & **RVC-over-EdgeTTS** & **ElevenLabs timestamps**: dùng trực tiếp `WordBoundary` được cộng dồn theo offset tuyệt đối của từng đoạn trong `stitcher.py` → độ lệch < 50ms, không tốn GPU!
   - Với các API/Zero-Shot không trả về word boundary: dùng chính mốc `[segment_start_ms, segment_end_ms]` thật của từng đoạn audio rồi chia nhỏ thành các câu phụ đề theo tỷ lệ số ký tự + dấu câu (chính xác tốt vì mỗi đoạn vốn đã ngắn 1–3 câu).
2. **Tầng 2 — Căn chỉnh tinh bằng `faster-whisper` (Tùy chọn cho độ khớp từng từ 100%)**:
   - Chạy qua worker cô lập `workers/whisper/` (CTranslate2 `small`/`medium` INT8/FP16 trên RTX 4050, tốn ~1–1.5 GB VRAM, giải phóng ngay sau khi chạy xong).
   - Bắt buộc dùng khi người dùng chọn chế độ **Import Audio có sẵn** không có kịch bản khớp sẵn, hoặc muốn phụ đề kiểu **highlight từng từ (TikTok Karaoke)** cho mọi nguồn TTS.

**Định dạng xuất & Kiểu dáng tiếng Việt (`.srt` & `.ass`)**:
- Mặc định chọn font hỗ trợ đủ dấu tiếng Việt (`Be Vietnam Pro`, `Roboto`, `Montserrat`, `Noto Sans`) — kiểm tra font tồn tại trên Windows `C:\Windows\Fonts` trước khi render.
- Hỗ trợ tùy biến trực quan: cỡ chữ (lưu theo `font_size_ratio`), màu chữ, màu viền, độ dày viền, hộp nền bán trong suốt (`BorderStyle=3`), vị trí dọc (`position_y_ratio`), số ký tự tối đa mỗi dòng (khác nhau giữa `16:9` ~42 ký tự và `9:16` ~24 ký tự để không tràn màn hình!).

---

### 3.8 Trình biên tập Video kéo thả & Preview trước khi xuất (PySide6)

Thiết kế giao diện theo **5 không gian làm việc (Workspaces)** dạng thanh điều hướng bên trái, mạch lạc theo đúng quy trình làm 1 tập truyện:

```text
+--------+---------------------------------------------------------------------+
|        | [Dự án: Tiên Nghịch - C01] [16:9 | 9:16] [Quick Preview] [Xuất Video]
| 1.Kịch +-----------------------------------+---------------------------------+
|   bản  |                                   |                                 |
| 2.Giọng|     PREVIEW CANVAS (QGraphicsView)|     THUỘC TÍNH (Inspector)      |
|   đọc  |   +---------------------------+   |  - Loại đối tượng: Logo PNG     |
| 3.Edit |   |  [Video nền 16:9 / 9:16]  |   |  - Vị trí X / Y (0..100%)       |
|   Video|   |        [Logo PNG ↘]       |   |  - Kích thước W / H (Khóa tỉ lệ)|
| 4.Xuất |   |   [Safe Zone TikTok/YT]   |   |  - Độ mờ (Opacity): 85%         |
|   Video|   |  "Phụ đề mẫu tiếng Việt"  |   |  - Xoay / Thứ tự lớp (Z-Index)  |
| 5.Batch|   +---------------------------+   |  - Khung giờ: Toàn video / Tự do|
|   Queue|     [◀◀] [▶ Play] [01:24 / 08:05] |  - [Nút] Thêm Logo / Ảnh / Chữ  |
|        +-----------------------------------+---------------------------------+
| [Cài   | MEDIA BIN (Kéo thả) | MULTI-TRACK TIMELINE (Zoom, Playhead, Undo)   |
|  đặt]  | - bg_rain.mp4       | V1 [======== Video nền (Loop) ==============] |
|        | - logo.png          | OV [======== Logo + Watermark ==============] |
|        | - bgm_guzheng.mp3   | A1 [~~~~~~ Giọng đọc TTS (Waveform) ~~~~~~~~] |
|        | [+] Nhập file...    | A2 [------ Nhạc nền BGM (Auto-Duck) --------] |
|        |                     | S1 [Sub1][Sub2][Sub3][Sub4][Sub5]...          |
+--------+---------------------+-----------------------------------------------+
```

#### Chi tiết kỹ thuật trình biên tập kéo thả thuần PySide6
1. **Interactive Canvas (`src/ui/widgets/canvas_view.py`)**:
   - Xây dựng trên `QGraphicsView` + `QGraphicsScene` với hình chữ nhật khung hình chuẩn (`16:9` hoặc `9:16`) luôn tự co giãn vừa cửa sổ (letterboxed viewport).
   - **Hỗ trợ kéo thả (Drag & Drop)**:
     - Kéo file trực tiếp từ **Windows Explorer** hoặc từ **Media Bin** thả vào Canvas để thêm ngay Video nền / Ảnh nền / Logo / Watermark PNG.
   - **Tương tác trực tiếp trên từng đối tượng (`OverlayGraphicsItem`)**:
     - Kéo chuột để di chuyển tự do + bắt dính (snap) vào tâm ngang/dọc và lề an toàn (`margin 5%`).
     - 8 điểm neo (handles) ở góc/cạnh để kéo phóng to/thu nhỏ (giữ `Shift` khóa tỷ lệ gốc).
     - Lớp phủ **Safe Zone Guide** bật/tắt được: hiển thị vùng bị che bởi nút like/comment/mô tả của TikTok/Shorts khi ở chế độ `9:16`.
     - Khung **Subtitle Preview Box** kéo lên/xuống được trực tiếp trên Canvas để chỉnh `position_y_ratio`.
   - Mọi thao tác kéo/resize/xóa/thêm đều đi qua **`QUndoStack`** (`Ctrl+Z` / `Ctrl+Y`).

2. **Multi-Track Drag-and-Drop Timeline (`src/ui/widgets/timeline_view.py`)**:
   - 5 track cố định rõ ràng:
     - `V1 — Video / Ảnh nền`: kéo nhiều clip video hoặc chuỗi ảnh nối tiếp nhau, kéo 2 mép clip để cắt (trim), bật `Loop to audio` tự lặp video nền khớp độ dài truyện, hoặc bật hiệu ứng `Ken Burns` (zoom nhẹ) nếu dùng ảnh tĩnh.
     - `OV — Logo / Watermark / Chữ`: kéo thả thanh thời lượng để hiện toàn bộ video hoặc chỉ hiện trong đoạn intro/outro.
     - `A1 — Giọng đọc TTS`: hiển thị sóng âm (waveform tính nền bằng `numpy`), đánh dấu ranh giới từng đoạn kịch bản; click đúp để nhảy sang sửa đoạn chữ tương ứng.
     - `A2 — Nhạc nền BGM / SFX`: kéo thả file nhạc nền, kéo chỉnh fade-in/fade-out, bật/tắt **Auto-Ducking** (tự động giảm âm lượng nhạc nền khi có tiếng đọc).
     - `S1 — Phụ đề`: hiện các khối phụ đề khớp sóng âm, kéo mép chỉnh thời điểm xuất hiện hoặc click sửa chữ trực tiếp.
   - Tương tác chuẩn editor: kéo thanh Playhead (scrubbing), `Space` để Play/Pause, `Ctrl + Cuộn chuột` để phóng to/thu nhỏ trục thời gian, nút tách clip (Split/Razor).

3. **Cơ chế Preview 2 tầng trước khi xuất ("bản preview trước khi xuất")**:
   - **Tầng 1 — Live Interactive Preview (Tức thì trên Canvas)**:
     - Khi kéo Playhead hoặc bấm Play: `PyAV` giải mã frame video nền ở thời điểm hiện tại (dùng bản proxy nhẹ nếu video 4K), vẽ chồng tất cả Logo/Watermark/Text và dòng phụ đề tại đúng `t_ms` trên `QGraphicsScene`, đồng bộ âm thanh với `QMediaPlayer` phát file `narration.wav` (+ BGM).
   - **Tầng 2 — Exact FFmpeg Quick Preview (WYSIWYG 100%)**:
     - Nút **"Xem Preview Chuẩn (15s)"**: cắt đúng đoạn 15 giây quanh Playhead, chạy **chính xác cùng hàm `build_filtergraph()` như lúc xuất bản cuối** với `h264_nvenc -preset p1` ở 720p (trên RTX 4050 chỉ mất ~1–2 giây!) rồi mở ngay trong khung phát video tích hợp (`preview_dialog.py`).
     - Người dùng kiểm tra chính xác màu sắc, font phụ đề `libass`, độ mờ watermark, âm lượng giọng + nhạc nền auto-ducking trước khi bấm xuất bản đầy đủ dài 30–60 phút!

---

### 3.9 Bộ máy Render Video FFmpeg + NVENC (16:9 & 9:16)

1. **Tự định vị FFmpeg (`src/video/ffmpeg_locator.py`)**:
   - Thứ tự tìm kiếm: (1) đường dẫn người dùng lưu trong Settings → (2) `shutil.which("ffmpeg")` → (3) các vị trí phổ biến gồm `D:\dowload\ffmpeg\bin\ffmpeg.exe`.
   - Kiểm tra tự động hỗ trợ `h264_nvenc` (chạy thử 1 frame null với RTX 4050) và fallback an toàn sang `libx264` nếu chạy trên máy không có NVIDIA GPU.
2. **Filtergraph Builder thuần túy (`src/video/filtergraph.py`)**:
   - Là **pure function** nhận `Project` + `(width, height, fps, time_range)` → trả về `list[str]` tham số dòng lệnh FFmpeg.
   - Xử lý khung hình **16:9 ↔ 9:16**:
     - `Cover`: `scale=W:H:force_original_aspect_ratio=increase,crop=W:H`
     - `Contain (Blur Background)`: nhân bản luồng video nền → làm mờ (`boxblur=20:5`) phóng kín khung + chồng video gốc giữ nguyên tỷ lệ ở giữa (kiểu cực chuộng trên TikTok/Shorts!).
   - Xử lý **Loop video nền**: `-stream_loop -1` (hoặc `concat` khi có nhiều clip nền) kết hợp `-t <audio_duration>`.
   - Xử lý **Logo / Watermark / Overlay**:
     - Chuyển tọa độ chuẩn hóa `[0..1]` sang pixel qua `src/video/coords.py` (cùng 1 hàm với Canvas!).
     - Áp dụng `scale`, `format=rgba,colorchannelmixer=aa=<opacity>`, `rotate` (nếu có), và `overlay=x=PX:y=PY:enable='between(t,START,END)'`.
   - Xử lý **Phụ đề `.ass`**:
     - Luôn đi qua hàm `escape_ffmpeg_filter_path()` để thoát ký tự Windows (`\` → `/`, `:` → `\:`, `'` → `\'`) cho bộ lọc `ass='...'`.
   - Xử lý **Âm thanh + BGM Auto-Ducking**:
     - Trộn `narration.wav` với `bgm` đã loop/fade; nếu bật Auto-Ducking dùng `asplit` + `sidechaincompress=threshold=0.03:ratio=6:attack=50:release=400` để nhạc nền tự hạ êm mỗi khi giọng đọc vang lên.
3. **Quản lý tiến trình & Hủy an toàn (`src/video/encoder.py`)**:
   - Truyền `-progress pipe:1 -nostats` để đọc `out_time_us`, `fps`, `speed`, tính `%` và `ETA` cập nhật mượt lên thanh tiến độ Qt.
   - Khi người dùng bấm Hủy hoặc đóng App: gửi `'q\n'` vào `stdin` → chờ 3s → `terminate()` → `kill()` đảm bảo không bao giờ sót tiến trình `ffmpeg.exe` khóa file trên Windows.

---

### 3.10 Hàng đợi xử lý hàng loạt nhiều chương (Batch Queue)

Thiết kế chuyên biệt cho quy trình MMO cày nhiều chương/tập liên tục (chạy tự động qua đêm):

1. **Project Template (`src/batch/template.py`)**:
   - Lưu trọn bộ thiết lập của 1 dự án chuẩn thành Template (không bao gồm API key): Prompt dịch/viết lại, Glossary bộ truyện, cấu hình TTS/giọng clone, thư mục video nền (chọn cố định hoặc xoay vòng ngẫu nhiên mỗi chương 1 nền!), bố cục Logo/Watermark, style Phụ đề, và Preset xuất (16:9, 9:16, hoặc xuất **cả 2 định dạng** cùng lúc).
2. **Nạp hàng loạt**:
   - Chọn cả thư mục chứa `chuong_01.txt .. chuong_50.txt` (tự sắp xếp theo số tự nhiên `natural sort`: 1, 2, ..., 10 thay vì 1, 10, 2) hoặc tách tự động từ 1 file `.txt`/`.epub` lớn theo regex tiêu đề chương (`第\d+章` / `Chương \d+`).
3. **State Machine có Checkpoint (SQLite `queue.db`)**:
   ```mermaid
   stateDiagram-v2
       [*] --> IMPORTED
       IMPORTED --> TRANSLATED: Gemini Translate
       TRANSLATED --> REWRITTEN: Gemini Rewrite
       REWRITTEN --> POLISHED: Polish + Pacing
       POLISHED --> TTS_DONE: TTS / Voice Clone (GPU Lock if local)
       TTS_DONE --> SUB_DONE: SRT / ASS Sync
       SUB_DONE --> RENDERED: FFmpeg NVENC (GPU Lock)
       RENDERED --> [*]
   ```
   - Mất mạng, hết quota Gemini, hoặc tắt máy giữa chừng ở Chương 12 chặng `TTS_DONE`: khi mở lại bấm **Resume**, hệ thống giữ nguyên các bản dịch & audio đã sinh và chạy tiếp ngay từ chặng `SUB_DONE` → **không tốn tiền API lại**.
4. **Điều phối tài nguyên thông minh**:
   - Bước gọi API mạng (Gemini / Cloud TTS) có bộ giới hạn tốc độ & tự động đổi API key khi gặp `429`.
   - Mọi bước đụng GPU (Zero-Shot TTS, RVC, `faster-whisper`, FFmpeg NVENC) đều phải đi qua khóa `gpu_lock` (`max_gpu_workers = 1`) để bảo vệ tuyệt đối mức **6 GB VRAM** của RTX 4050.

---

### 3.11 Bảo mật API Key, Caching & Quản lý VRAM 6 GB

1. **Bảo mật API Key (`src/core/secrets.py`)**:
   - Toàn bộ API key (Gemini key pool, ElevenLabs, OpenAI, Google Cloud, Vbee, FPT.AI, Viettel AI, Fish Audio, MiniMax) được lưu qua **`keyring`** (Windows Credential Locker / DPAPI).
   - File `project.json`, Template xuất ra chia sẻ, và log lỗi tuyệt đối **không chứa API key** (bộ lọc log tự động che `AIza...`, `sk-...`, `Bearer ...`).
2. **Chiến lược Cache tiết kiệm chi phí (`src/core/cache.py`)**:
   - Cache AI theo `sha256(source_text + model + prompt_version + rewrite_level + glossary_hash)`.
   - Cache TTS từng đoạn theo `sha256(segment_text + provider + voice + rate + pitch + clone_file_fingerprint)`.
   - Có nút dọn cache trong Settings (hiển thị dung lượng chiếm dụng thực tế).
3. **Kỷ luật VRAM 6 GB (RTX 4050 Laptop)**:
   - Mỗi local AI worker (`workers/tts_clone`, `workers/rvc`, `workers/whisper`) chạy như 1 subprocess độc lập.
   - Hỗ trợ chế độ `idle_unload_seconds` (tự thoát worker sau khi chạy xong chặng hoặc khi đổi sang bước GPU khác như chuyển từ RVC → FFmpeg NVENC) để trả lại 100% VRAM cho Windows & NVENC.
   - Giao diện luôn hiển thị chỉ báo nhỏ ở thanh trạng thái (Status Bar): `GPU: RTX 4050 | Trạng thái: Rảnh / Đang chạy RVC / Đang Render NVENC`.

---

### 3.12 Quy tắc bất biến & Quản trị rủi ro

| Rủi ro thực tế | Hậu quả nếu bỏ qua | Biện pháp phòng ngừa bắt buộc (đã đưa vào `AGENTS.md`) |
|---|---|---|
| **Tràn VRAM 6 GB (CUDA OOM)** | Crash giữa batch đêm khi chạy RVC + Whisper + NVENC cùng lúc | Khóa `max_gpu_workers = 1`, tách subprocess worker, tự giải phóng VRAM trước khi đổi chặng |
| **Xung đột Python 3.13 & thư viện AI cũ** | Không cài được RVC / fairseq / XTTS hoặc hỏng PySide6 | App chính chạy `uv` Python 3.12; mỗi worker AI có `pyproject.toml` & venv Python 3.10/3.11 riêng biệt giao tiếp JSON-over-stdio |
| **Lệch tọa độ Preview vs Export** | Kéo logo đẹp trên Canvas nhưng xuất video bị nhảy vị trí/sai kích thước | Lưu tọa độ chuẩn hóa `[0..1]`, dùng chung 1 module `src/video/coords.py` cho cả `QGraphicsScene` và FFmpeg |
| **Lỗi đường dẫn Windows trong FFmpeg `ass=`** | Lỗi lọc phụ đề vì dấu `:` trong `E:\...` bị FFmpeg hiểu nhầm là dấu ngăn tham số | Bắt buộc đi qua `escape_ffmpeg_filter_path()` và có unit test đường dẫn tiếng Việt/dấu cách |
| **FPT.AI / Vbee trả URL async** | Tải về file 0 byte hoặc lỗi 404 vì server chưa tạo xong audio | Adapter tự động retry polling với backoff và kiểm tra `Content-Type`/file size > 0 |
| **Đơ giao diện PySide6 ("Not Responding")** | Treo app khi gọi Gemini, tạo TTS, hoặc render video dài | Mọi tác vụ I/O, AI, FFmpeg chạy trên `QThreadPool`/`QProcess`, cập nhật UI qua Qt Signal |
| **Hỏng `project.json` khi mất điện** | Mất trắng kịch bản & bố cục đang sửa | Ghi file nguyên tử (atomic write: ghi `.tmp` → `fsync` → `os.replace`) + giữ bản backup `.bak` |
| **Lãng phí tiền API khi chỉnh 1 câu** | Sửa 1 lỗi chính tả phải render lại toàn bộ chương 30 phút | Chia theo `Segment` + cache theo SHA-256; sửa câu nào chỉ gọi TTS lại đúng câu đó |

---

## 4. Passes (Lộ trình triển khai từng giai đoạn & Kiểm thử)

> Tuân thủ **dotplan v2**: Mỗi Pass là một cột mốc độc lập, chia thành các commit nhỏ đi kèm test. Không nhảy sang Pass sau khi các kiểm thử của Pass hiện tại chưa xanh. Các Pass có nhãn `[Review Gate]` là bước khó đảo ngược — cần rà soát kỹ thiết kế/hợp đồng trước khi chốt.

### Pass 0 — Khởi tạo dự án `uv`, Khung PySide6, Core Schema & Bảo mật API Key `[Review Gate]`
- **Mục tiêu**: Dựng bộ khung ứng dụng chạy được trên Windows, định nghĩa schema `project.json` chuẩn, quản lý API key an toàn, và thiết lập pipeline kiểm thử tự động.
- **Thành phần triển khai**:
  - `pyproject.toml` (Python 3.12 via `uv`, `PySide6`, `pydantic`, `httpx`, `keyring`, `edge-tts`, `numpy`, `soundfile`, `av`, `google-genai`; dev deps: `pytest`, `pytest-qt`, `ruff`, `pyright`).
  - `src/core/`: `models.py`, `config.py`, `secrets.py`, `project_store.py` (atomic write), `cache.py`, `logging_setup.py`.
  - `src/app/`: `main.py`, `container.py`, `theme.qss`.
  - `src/ui/main_window.py` (khung 5 tab + thanh trạng thái) & `src/ui/widgets/settings_dialog.py` (nhập/ẩn API keys, chọn đường dẫn FFmpeg).
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run ruff check src tests` và `uv run pytest tests/core/ tests/ui/` pass 100%.
  - Tạo mới, lưu, đóng, mở lại 1 dự án `project.json` không mất dữ liệu; kiểm tra `project.json` hoàn toàn không chứa API key.
  - Khởi chạy `uv run python -m src.app.main` mở giao diện Dark Studio mượt, tự phát hiện `D:\dowload\ffmpeg\bin\ffmpeg.exe` và RTX 4050.

### Pass 1 — Pipeline AI Gemini (Dịch thuật, Viết lại tránh bản quyền, Trau chuốt & Nhịp) `[Review Gate]`
- **Mục tiêu**: Hoàn thiện trọn vẹn luồng xử lý văn bản Trung → kịch bản audio Việt hoàn chỉnh có phân đoạn & thẻ nhịp.
- **Thành phần triển khai**:
  - `src/ai/`: `key_pool.py` (xoay key + backoff 429), `gemini_client.py`, `chunker.py`, `glossary.py`, `prompts.py`, `pacing.py`, `pipeline.py`.
  - `src/ui/widgets/script_workspace.py`: nhập truyện (dán text / `.txt` / `.docx` / `.epub`), quản lý Glossary, chọn mức độ viết lại tránh bản quyền (Nhẹ/Trung bình/Sâu), chạy từng bước hoặc chạy 1-click, khung **Diff 3 cột** và chỉnh sửa tay trực tiếp.
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run pytest tests/ai/` pass với mock Gemini responses (test chunking 10.000 chữ Trung giữ ngữ cảnh, test xoay vòng khi key 1 trả 429, test parser thẻ `[pause:0.8s]` thành `segments`).
  - Test thực tế với 1 chương truyện Trung ngắn dùng API key thật (opt-in): bản dịch giữ đúng tên nhân vật trong Glossary, bản viết lại tránh trùng câu gốc, bản trau chuốt sinh danh sách `Segment` chuẩn.

### Pass 2 — Hệ thống TTS Đa Nguồn (EdgeTTS + Tất cả Cloud API) & Bộ Ghép Nhịp Audio `[Review Gate]`
- **Mục tiêu**: Chuyển danh sách `Segment` thành audio hoàn chỉnh có nhịp nghỉ tự nhiên, chuẩn hóa `-14 LUFS`, hỗ trợ EdgeTTS và đầy đủ các nhà cung cấp AI TTS dùng API key.
- **Thành phần triển khai**:
  - `src/tts/base.py`, `registry.py`, `stitcher.py`.
  - `src/tts/providers/`: `edge_tts_provider.py`, `gemini_tts.py`, `elevenlabs_tts.py`, `openai_tts.py`, `vbee_tts.py`, `fpt_tts.py` (kèm async polling), `viettel_tts.py`, `fish_audio_tts.py`, `minimax_tts.py`, `local_import.py`.
  - `src/ui/widgets/voice_workspace.py`: danh sách đoạn thoại chỉnh `pause_after_ms` / tốc độ / cao độ, chọn provider & giọng, nút "Kiểm tra API Key", nghe thử từng đoạn, tổng hợp toàn chương (tận dụng cache SHA-256).
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run pytest tests/tts/` pass 100% (mock HTTP test cho từng provider, test async polling FPT.AI, test cache hit không gọi lại provider khi chỉ sửa 1 đoạn, test `stitcher` ghép audio khác sample rate + chèn đúng số ms silence).
  - Test thực tế EdgeTTS tiếng Việt tạo được `narration.wav` sạch, đo được loudness gần `-14 LUFS`, nghe thử từng đoạn tức thì trên UI.

### Pass 3 — Clone Giọng Cục Bộ (Zero-Shot `.wav/.mp3` & RVC `.pth/.index` + EdgeTTS) `[Review Gate]`
- **Mục tiêu**: Cho phép người dùng trỏ trực tiếp file giọng clone đã có sẵn trên máy và chạy ổn định trên RTX 4050 (6 GB VRAM) qua worker tách biệt.
- **Thành phần triển khai**:
  - `workers/protocol.py` (JSON-over-stdio, progress events, graceful shutdown).
  - `workers/rvc/` (`pyproject.toml` Python 3.10/3.11 + `worker.py` chạy RVC RMVPE nhận `.pth` + optional `.index`) & `src/tts/providers/local_rvc.py` (EdgeTTS → RVC).
  - `workers/tts_clone/` (`pyproject.toml` Python 3.11 + `worker.py` chạy Zero-Shot TTS nhận file `.wav`/`.mp3` 5–30s, hỗ trợ F5-TTS-VN / VieNeu-TTS / XTTS-v2) & `src/tts/providers/local_zeroshot.py`.
  - Nút trình hướng dẫn cài/kiểm tra trạng thái worker (`Setup / Verify Local Worker`) trong Settings để cài đặt gọn bằng `uv`.
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run pytest tests/workers/` pass với stub worker (test timeout, báo lỗi thiếu model, giải phóng tiến trình).
  - Kiểm thử thực tế trên RTX 4050: chạy 1 đoạn 30 giây bằng **RVC (`.pth`)** và **Zero-Shot (`.wav`)**, theo dõi `nvidia-smi` xác nhận VRAM đỉnh < 5.2 GB và VRAM trả về mức nền sau khi worker kết thúc.

### Pass 4 — Phụ đề Tự Động (SRT/ASS) Đồng Bộ Giọng Đọc
- **Mục tiêu**: Sinh tự động file `.srt` và `.ass` tiếng Việt khớp nhịp thoại cho mọi nguồn giọng đọc.
- **Thành phần triển khai**:
  - `src/subtitles/`: `models.py`, `aligner.py` (thu thập `WordBoundary` từ EdgeTTS/RVC, fallback theo segment duration, và tích hợp tùy chọn `workers/whisper/` chạy `faster-whisper`), `formatter.py` (ngắt dòng tối ưu cho 16:9 và 9:16, xuất `.srt` & `.ass`).
  - Bảng chỉnh sửa kiểu phụ đề (font, cỡ, màu, viền, hộp nền, vị trí Y) trong Editor.
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run pytest tests/subtitles/` pass (golden test file `.ass` chuẩn UTF-8 không vỡ dấu tiếng Việt, không chồng chéo timestamp, số ký tự/dòng đúng giới hạn).
  - Phát thử `narration.wav` kèm phụ đề hiển thị đồng bộ khớp giọng nói.

### Pass 5 — Bộ Máy Video FFmpeg + NVENC & Quick Preview Engine `[Review Gate]`
- **Mục tiêu**: Xây dựng tầng render video chắc chắn trước khi nối vào UI kéo thả, đảm bảo 100% tính quyết định (deterministic) và tương thích đường dẫn Windows.
- **Thành phần triển khai**:
  - `src/video/`: `ffmpeg_locator.py`, `prober.py`, `coords.py`, `filtergraph.py`, `encoder.py`, `preview.py`.
  - Hỗ trợ đủ: `16:9` (1920x1080), `9:16` (1080x1920, Cover & Blur-Contain), Loop video nền, Logo/Watermark có độ mờ & khung giờ hiện, burn-in `.ass`, trộn BGM có Auto-Ducking, tăng tốc `h264_nvenc` (tự fallback `libx264`).
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run pytest tests/video/` pass 100%: golden tests cho `filter_complex` (cả 16:9 & 9:16), test thoát ký tự đường dẫn Windows có dấu cách & tiếng Việt, test tọa độ `coords.py`, test hủy tiến trình FFmpeg không để sót `ffmpeg.exe`.
  - Smoke test render thật 1 video 5 giây bằng `h264_nvenc` (có logo PNG + phụ đề tiếng Việt + BGM ducking) và kiểm chứng bằng `ffprobe` (đúng độ phân giải, 30fps, có đủ luồng video & audio).

### Pass 6 — Trình Biên Tập Video Kéo Thả & Preview Trực Quan (PySide6)
- **Mục tiêu**: Cung cấp trải nghiệm kéo thả video nền, logo/watermark, chữ, nhạc nền, phụ đề và xem trước ngay trong phần mềm trước khi xuất.
- **Thành phần triển khai**:
  - `src/ui/widgets/canvas_view.py` (`QGraphicsView`: khung video nền live frame từ `PyAV`, kéo thả file từ Explorer/Media Bin, kéo di chuyển & resize 8 điểm neo, Safe Zone 16:9 / 9:16, khung kéo vị trí phụ đề).
  - `src/ui/widgets/timeline_view.py` (5 track: Video, Overlay, Voice Waveform, BGM, Subtitle; scrub Playhead, kéo trim/di chuyển clip, zoom trục thời gian, `QUndoStack` Undo/Redo).
  - `src/ui/widgets/editor_workspace.py`, `preview_dialog.py` (phát Quick Preview 15s chuẩn FFmpeg), `export_workspace.py`.
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run pytest tests/ui/` (`pytest-qt` test thao tác kéo đổi tọa độ cập nhật đúng `project.json` theo hệ `[0..1]`, test Undo/Redo).
  - Kiểm thử thủ công WYSIWYG: kéo logo vào 4 góc & chỉnh độ mờ 60%, đặt phụ đề ở 85% chiều cao → bấm **Quick Preview 15s** → so sánh khung hình xuất ra khớp chính xác với Canvas.

### Pass 7 — Hàng Đợi Xử Lý Hàng Loạt Nhiều Chương (Batch Queue & Template) `[Review Gate]`
- **Mục tiêu**: Tự động hóa hoàn chỉnh dây chuyền MMO cho 10–100 chương liên tiếp có khả năng phục hồi sau lỗi.
- **Thành phần triển khai**:
  - `src/batch/`: `db.py` (SQLite `queue.db`), `gpu_lock.py` (`max_gpu_workers=1`), `template.py`, `runner.py`.
  - `src/ui/widgets/batch_workspace.py`: nạp thư mục chương (`natural sort`) hoặc tách file lớn, chọn Template, theo dõi bảng tiến độ theo từng chặng (`TRANSLATED → REWRITTEN → POLISHED → TTS_DONE → SUB_DONE → RENDERED`), nút Pause / Resume / Retry Failed.
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - `uv run pytest tests/batch/` pass: test giả lập crash giữa chặng `TTS_DONE` rồi khởi động lại vẫn giữ nguyên bản dịch và chạy tiếp đúng từ `SUB_DONE`; test xác nhận không có 2 tác vụ GPU chạy song song.
  - Chạy thực tế 1 batch 3 chương ngắn end-to-end ra đủ 3 file `.mp4` hoàn chỉnh.

### Pass 8 — Hoàn Thiện UX, Stress Test & Đóng Gói Sử Dụng Hàng Ngày
- **Mục tiêu**: Đánh bóng độ ổn định, tốc độ phản hồi UI, tối ưu lưu trữ cache, và tạo launcher chạy 1-click trên Windows.
- **Thành phần triển khai**:
  - Trình dọn cache/tệp tạm tự động, hiển thị ước lượng dung lượng & thời gian render.
  - Script `run.bat` mở trực tiếp ứng dụng qua `uv run` không cần mở terminal thủ công.
  - Kiểm thử tải nặng (1 chương dài 15.000 chữ Trung → video 15–20 phút) cho cả `16:9` và `9:16`, rà soát rò rỉ RAM/VRAM và tiến trình nền.
- **Cách kiểm chứng hoàn thành (Done Criteria)**:
  - Toàn bộ bộ test (`uv run ruff check src tests` + `uv run pytest`) xanh 100%.
  - Hoàn thành 1 video truyện audio thực tế 16:9 và 1 video 9:16 từ nguồn tiếng Trung gốc tới file `.mp4` cuối cùng mà không lỗi, không treo UI, không tràn VRAM.

