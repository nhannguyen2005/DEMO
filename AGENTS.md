# Audio Story Studio

Desktop PySide6 tool for MMO Chinese-to-Vietnamese audio story production: Gemini AI translation/rewrite/polishing, multi-provider TTS & local voice cloning (Zero-Shot + RVC), drag-and-drop video/watermark editor, preview, synchronized subtitles, NVENC export, and batch queue. See `README.md` for setup and `docs/audio-story-studio/README.md` for the full architecture and phased plan.

## Working here

- Do what was asked, the simplest way that meets it. Experiments, new tooling and paid runs nobody asked for are
  proposals: say what they cost and what decision their result would change, and wait. If the work grows well past
  what you first expected, stop and tell the user: what you expected, where it is now, and a smaller way to finish.
- When you're repeating something the project has done before, reversing an earlier decision, or changing code
  whose purpose isn't clear, look at its history (`git log -- <path>`, `git log -S<symbol>`, `git blame`) and
  open the commits that explain it.
- The checks below are the minimum for what you touched. Run them again after any merge, rebase or conflict
  resolution.
- Commit small: one change per commit, each passing its checks. The subject says what changed, and the trap if
  there was one, in words a search would find. Unless the diff says it, the body gives the why, what you ruled
  out, what you ran (with numbers) and what you didn't test.
- Leave each fixed bug's reproduction behind as a test or a script.
- A step that's hard to reverse (schema, auth, money, external API) or several sessions long: design it in
  `docs/<topic>/` first. Judge each step on its own, not by the riskiest part of the project. Measure with the
  checks below or existing tools before writing new ones. Have a fresh session review the work (the design first,
  when that could save rework), from a different model family when one at least as capable is available, and ask
  it what to cut or do more simply, not only what's missing.
- Code and the running system outrank this file and every doc. When they disagree, fix the file in the same
  commit. When the project's code breaks unnoticed, add a rule here, with a check if one can be written; tooling
  built for one task doesn't get rules. Delete rules whose code is gone.

## Map

- `run.bat`: One-click Windows launcher resolving `uv`, auto-syncing Python 3.12 `.venv`, and launching `src.app.main`.
- `docs/audio-story-studio/`: Master architecture, schemas, UI/pipeline specs, and phased pass plan (`README.md`).
- `.agents/skills/`: Installed workspace skills (`dotplan`, `pydantic`, `python-testing-patterns`, `machine-learning`, `pandas-data-analysis`, `python-executor`).
- `src/app/`: PySide6 application bootstrap (`main.py`), DI container (`container.py`), Dark Studio Qt theme (`theme.qss`).
- `src/core/`: Canonical Pydantic v2 models (`models.py`), config & hardware probe (`config.py`), global `GpuLock` (`gpu_lock.py`), OS keyring secrets & redaction (`secrets.py`), zero-billing API key connection probes (`api_probe.py`), atomic `project.json` store (`project_store.py`), SHA-256 cache with age/LRU pruning & temp preview cleanup (`cache.py`), redacted logging (`logging_setup.py`).
- `src/ai/`: Story importer `.txt`/`.docx`/`.epub` + CN ad cleaner (`importer.py`), `GeminiKeyPool` 429 rotation (`key_pool.py`), `GeminiClient` (`gemini_client.py`), sliding-window chunker (`chunker.py`), `GlossaryStore` (`glossary.py`), CN->VI/rewrite/polish prompts (`prompts.py`), `[pause:...]` pacing parser (`pacing.py`), cached `ScriptPipeline` + HTML diff (`pipeline.py`).
- `src/tts/`: Unified `TTSProvider` protocol (`base.py`), `TTSRegistry` (`registry.py`), SHA-256 cached `TTSEngine` (`engine.py`), 48kHz audio stitcher & `-14 LUFS` normalizer (`stitcher.py`), JSON-stdio `WorkerManager` (`worker_client.py`), and all 13 adapters (`providers/`: EdgeTTS, Gemini/Google, ElevenLabs, OpenAI, Vbee, FPT.AI async poll, Viettel AI, Fish Audio, MiniMax, local Zero-Shot `.wav/.mp3`, local RVC `.pth/.index` + EdgeTTS, local audio import).
- `src/subtitles/`: Pydantic timing ingestion (`models.py`), 2-tier `SubtitleAligner` (`aligner.py` — native `WordBoundary` + segment fallback + optional `faster-whisper`), Vietnamese SRT/ASS formatter with balanced wrapping, font fallback, and karaoke `{\kf}` (`formatter.py`).
- `src/video/`: Normalized `[0..1]` WYSIWYG coordinate math & Windows FFmpeg path escaping (`coords.py`), FFmpeg/NVENC runtime capability probe (`ffmpeg_locator.py`), `ffprobe` media metadata prober (`prober.py`), pure deterministic `filter_complex` builder (`filtergraph.py`), managed FFmpeg encoder with GPU lock, NVENC->x264 fallback, clean termination & file-size/ETA estimator (`encoder.py`), PyAV frame grabber & 15s Quick Preview renderer (`preview.py`).
- `src/ui/`: PySide6 `MainWindow` 5-workspace shell (`main_window.py`), Tab 1 `ScriptWorkspace` (`widgets/script_workspace.py`), Tab 2 `VoiceWorkspace` + `SubtitlePanel` (`widgets/voice_workspace.py`, `widgets/subtitle_panel.py`), Tab 3 `EditorWorkspace` + WYSIWYG `CanvasView` + 5-track `TimelineView` + `PreviewDialog` (`widgets/editor_workspace.py`, `widgets/canvas_view.py`, `widgets/timeline_view.py`, `widgets/preview_dialog.py`), Tab 4 `ExportWorkspace` (`widgets/export_workspace.py`), Tab 5 `BatchWorkspace` (`widgets/batch_workspace.py`), and encrypted Settings & API Keys dialog (`widgets/settings_dialog.py`).
- `src/batch/`: Persistent SQLite WAL chapter queue (`db.py`), reusable API-key-free `BatchTemplate` + natural-sort/regex chapter importer (`template.py`), stage-level checkpoint/resume `BatchRunner` (`runner.py`), and global GPU mutex alias (`gpu_lock.py`, `max_gpu_workers=1`).
- `workers/`: Shared stdlib NDJSON protocol (`protocol.py`), isolated `uv` Python 3.11 workers for Zero-Shot voice cloning (`tts_clone/`), RVC conversion (`rvc/`), and optional `faster-whisper` subtitle alignment (`whisper/`).
- `tests/`: Shared fixtures & headless Qt setup (`conftest.py`), unit & golden suites (`tests/core/`, `tests/ai/`, `tests/tts/`, `tests/subtitles/`, `tests/video/`, `tests/batch/`, `tests/workers/`), headless `pytest-qt` UI tests (`tests/ui/`), and 15k-char / 16:9+9:16 end-to-end stress suite (`tests/test_e2e_stress.py`).

## Rules

### Hardware & Environment (RTX 4050 6 GB VRAM / Windows)
- **Strict 6 GB VRAM serialization (`max_gpu_workers = 1`).** Target machine has an RTX 4050 Laptop GPU (6141 MiB VRAM); loading Zero-Shot TTS, RVC, `faster-whisper`, or NVENC concurrently causes CUDA OOM. Always acquire `GpuLock` (`src/core/gpu_lock.py`), run heavy local ML models inside isolated worker subprocesses (`WorkerManager` automatically shuts down any other running ML worker on switch), and release VRAM (`unload` / worker exit) before the next GPU stage. Check: `uv run python -m pytest tests/tts/test_local_clone.py tests/workers/test_protocol_and_client.py`.
- **Isolate local AI ML dependencies from the PySide6 GUI venv.** System Python is 3.13 while RVC/Zero-Shot packages pin older Python (3.10/3.11) and `torch`/`numpy` versions that break PySide6. Never add `torch`, `fairseq`, or RVC libraries to root `pyproject.toml`; invoke them through `workers/<name>/` via JSON-over-stdio. Check: `uv run python -m pytest tests/core/test_dependencies.py`.
- **Do not hardcode FFmpeg paths.** FFmpeg currently lives at `D:\dowload\ffmpeg\bin\ffmpeg.exe` on this machine, not necessarily on default `PATH`. Resolve FFmpeg via user config -> `PATH` -> auto-probe (`src/core/config.py`), and verify `ffmpeg` + `ffprobe` on startup. Check: `uv run python -m pytest tests/core/test_config.py`.
- **Invoke pytest via `uv run python -m pytest` on Windows.** Direct `uv run pytest` can fail under Windows sandboxes with `uv trampoline failed to canonicalize script path`, whereas `uv run python -m pytest` runs reliably everywhere and honors `tests/conftest.py` (`QT_QPA_PLATFORM=offscreen`). Check: `uv run python -m pytest`.

### Preview & Export Parity (WYSIWYG)
- **Normalized coordinates only for all canvas overlays.** Logos, watermarks, text banners, and subtitle boxes in `project.json` must store `[0.0, 1.0]` ratios relative to canvas width/height, never raw widget or 1080p pixel values. Both PySide6 `QGraphicsItem` placement and FFmpeg `overlay` expressions must call `src/video/coords.py`. Check: `uv run python -m pytest tests/video/test_coords_parity.py`.
- **Escape Windows paths inside FFmpeg filter strings.** Passing raw `E:\path\sub.ass` to FFmpeg `ass=` fails silently or errors because `:` is a filter option separator. Always format paths through `escape_ffmpeg_filter_path()` (`\` -> `/`, `:` -> `\:`, `'` -> `\'`, `[`/`]`/`\,`/`\;`). Check: `uv run python -m pytest tests/video/test_filtergraph.py tests/video/test_ffmpeg_smoke.py`.
- **Cleanly terminate child FFmpeg/worker processes on cancel or app close.** Orphan `ffmpeg.exe` processes keep file handles locked on Windows and silently consume GPU/CPU. Send graceful stop (`q`), wait with timeout, then terminate process tree on abort/exit via `terminate_ffmpeg_process()` (`src/video/encoder.py`). Check: `uv run python -m pytest tests/video/test_process_cleanup.py`.
- **ASS colors use `&HAABBGGRR` (BGR order + inverted alpha).** In Advanced SubStation Alpha, `00` is fully opaque and `FF` is fully transparent, and red/blue bytes are swapped relative to `#RRGGBB`. Always convert colors through `hex_to_ass_color()` (`src/subtitles/formatter.py`) and validate `#RRGGBB` in Pydantic models. Check: `uv run python -m pytest tests/subtitles/test_subtitles.py`.

### AI Cost, Caching & Secrets
- **Never store API keys in project files, git, or plain logs.** Keys for Gemini and all TTS providers must live exclusively in `src/core/secrets.py` (Windows `keyring` / DPAPI) and be redacted from exception logs; `ProjectStore.save_project()` also refuses to write if secret patterns appear in `project.json`. Check: `uv run python -m pytest tests/core/test_secrets.py tests/core/test_project_store.py`.
- **Content-addressed TTS segment caching & checkpointed batch stages.** Cache synthesized audio by `sha256(text, provider, voice_id, speed, pitch, model_hash, sample_rate)` so editing one sentence or retrying a failed batch chapter never re-bills Gemini or paid TTS APIs. Check: `uv run python -m pytest tests/tts/test_cache.py`.

### Qt UI Stability
- **Never run network I/O, ML inference, or FFmpeg on the Qt main thread.** Blocking the GUI thread freezes drag-and-drop and crashes Windows responsiveness ("Not Responding"). All async work must run in `QThreadPool`/`QProcess` workers communicating via typed Qt signals. Check: manual: verify UI remains responsive (60fps drag/scrub) during Gemini translate, TTS synthesis, and NVENC export.

## Checks

| When you touch | Run |
|---|---|
| docs / planning only | manual: verify links, status table in `docs/audio-story-studio/README.md`, and `AGENTS.md` map match |
| anything | `uv run ruff check src workers tests` and `uv run python -m pytest` (uses mocked AI/TTS providers, stub workers, and in-memory secrets; never spends paid API credits) |
| `src/core/` | `uv run python -m pytest tests/core/` |
| `src/ai/` | `uv run python -m pytest tests/ai/` (mocked `google-genai` responses; live API smoke test is opt-in via `-m live_api`) |
| `src/tts/` | `uv run python -m pytest tests/tts/` (mocked HTTP providers; EdgeTTS/worker integration tests via `-m integration`) |
| `src/subtitles/` | `uv run python -m pytest tests/subtitles/` (includes UTF-8 Vietnamese diacritics & ASS timing golden tests) |
| `src/video/` | `uv run python -m pytest tests/video/` (filtergraph golden tests + 2s synthetic FFmpeg NVENC/x264 smoke test) |
| `src/ui/` | `uv run python -m pytest tests/ui/` (headless `pytest-qt` tests) + manual: verify drag-and-drop & preview/export parity |
| `src/batch/` | `uv run python -m pytest tests/batch/` (SQLite resume, crash recovery, and `max_gpu_workers=1` lock tests) |
| `workers/` | `uv run python -m pytest tests/workers/` (JSON-stdio protocol contract tests with stub worker) |

