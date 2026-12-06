<p align="center">
  <img src="website/icon.png" alt="DocuMind logo" width="112">
</p>

<h1 align="center">DocuMind</h1>

<p align="center">
  Chat with your documents, on your own computer.<br>
  A desktop app for macOS, Windows and Linux.
</p>

<p align="center">
  <a href="https://documind-desktop.onrender.com">Website</a> ·
  <a href="https://github.com/harshsatbhai/DocuMind/releases/latest">Download</a> ·
  <a href="https://forms.gle/YP5ZdeRf3WjQjMK27">Send feedback</a> ·
  <a href="https://github.com/harshsatbhai/DocuMind/issues/new?template=bug_report.yml">Report a problem</a>
</p>

---

DocuMind lets you upload PDFs, spreadsheets, slides, code and images, then ask questions about
them in plain language. Answers come from your documents and name the file and page they used.

By default everything runs **offline and private**: the AI models run on your computer through
[Ollama](https://ollama.com), and your documents, chats and settings are stored only on your
computer. If you prefer, you can switch to online models with your own NVIDIA API key in Settings.

## Features

- **Ask questions across all your documents** and get answers with the source file and page.
- **Many file types** (see the list below), including scanned PDFs and photos of text, read with OCR.
- **Charts in PowerPoint**: the data behind bar, line, pie, scatter, waterfall, funnel, treemap
  and other charts is read directly from the file; screenshots of charts are read too.
- **Photos without text** (a product, a part, a tool) are described by an image model, so you can
  ask what something is and what it's used for.
- **Large files**: 500-page PDFs are handled without freezing the app.
- **Secrets stay hidden online**: in online mode, API keys, passwords and card numbers are
  replaced before anything is sent, and shown masked in answers (you can change this in Settings).
- **Your data, your control**: "Delete all my data" in Settings removes everything DocuMind stored.
- **Updates itself**: when a new version is out, DocuMind offers to install it and restarts.
  The check only asks GitHub for the newest version number; nothing about your documents is sent.

## Supported files

| Kind | Extensions |
|---|---|
| Documents | `.pdf` `.docx` `.txt` `.md` `.html` `.log` |
| Spreadsheets and data | `.xlsx` `.csv` `.tsv` |
| Presentations | `.pptx` (older `.ppt` files: save as `.pptx` first) |
| Images | `.jpg` `.jpeg` `.png` `.webp` `.bmp` `.tif` `.tiff` |
| Code | `.py` `.js` `.jsx` `.ts` `.tsx` `.java` `.kt` `.go` `.rs` `.swift` `.c` `.cpp` and more, plus `Dockerfile` and `Makefile` |
| Config | `.json` `.yaml` `.yml` `.toml` `.ini` `.cfg` `.conf` `.xml` `.properties` |

## Install

1. Download the installer for your computer from the
   [latest release](https://github.com/harshsatbhai/DocuMind/releases/latest) or the
   [website](https://documind-desktop.onrender.com).
2. Open DocuMind. Settings walks you through the offline setup:
   - **Download Ollama**, the free app that runs the AI on your computer, and install it.
     DocuMind notices by itself when it's ready (or offers **Start Ollama** if it isn't running).
   - Click **Download models** (one time, about 7 GB). A progress bar for each model shows how much
     is left and about how long it will take. You can cancel and continue later.

   Prefer Terminal? The same in commands:

   ```bash
   ollama pull qwen3.5:9b         # answers questions and reads photos and chart screenshots
   ollama pull nomic-embed-text   # finds the right passages in your documents
   ```

   One model, Qwen 3.5, both answers and reads images, so DocuMind never has to switch between
   two models. On computers with 8 GB of memory, DocuMind uses `qwen3.5:4b` instead.

The installers are not yet signed, so macOS and Windows show a warning the first time you open
DocuMind. The website explains how to open it anyway.

### Online mode (optional)

In **Settings → Online (NVIDIA)**, paste your NVIDIA API key (free from
[build.nvidia.com](https://build.nvidia.com)). DocuMind tests the key straight away; no restart is
needed. One key covers answering, image analysis and search.

## How it works

```
Upload → read and split into passages (OCR for scans, chart data for slides, image model for photos)
       → turn each passage into an embedding (nomic-embed-text) → store in SQLite on your computer

Question → find the most relevant passages → the language model answers from them, with sources
```

- **App**: [Tauri 2](https://tauri.app) with a React interface (`frontend/`).
- **Engine**: a Python backend (`backend/`) that runs hidden next to the app, listening only on
  `127.0.0.1` with a random token.
- **Storage**: SQLite in the app-data folder
  (macOS `~/Library/Application Support/com.documind.app`,
  Windows `%APPDATA%\com.documind.app`, Linux `~/.local/share/com.documind.app`).

## Build from source

See [DESKTOP.md](DESKTOP.md) for setup, running in development, building installers and making a
release. In short:

```bash
pip install -r backend/requirements-desktop.txt
cd frontend && npm install && cd ..
python scripts/build_backend.py
cd frontend && npm run desktop:dev
```

## Feedback

Ideas, likes and dislikes are welcome in the short, anonymous [feedback form](https://forms.gle/YP5ZdeRf3WjQjMK27),
also under **Send feedback** in the app's Settings.

## Report a problem

Use **Report a problem** in the app's Settings, or
[open an issue](https://github.com/harshsatbhai/DocuMind/issues/new?template=bug_report.yml).
The app fills in your version and system details; it never includes your documents or file names.

## Author

**Harshwardhan Satbhai** ([@harshsatbhai](https://github.com/harshsatbhai))

## Licence

DocuMind is released under the [MIT Licence](LICENSE).
