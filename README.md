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
   - Click **Download models** (one time, about 7 GB). A progress bar for each model shows how
     much is left and about how long it will take. You can cancel and continue later.

   Prefer Terminal? The same in commands:

   ```bash
   ollama pull qwen3.5:4b         # LLM: answers questions, thinks first when a question needs it
   ollama pull qwen3-vl:4b-thinking  # vision: reads photos, charts and pictures in documents
   ollama pull embeddinggemma:300m  # embedding: finds the right passages in your documents
   ```

   These three default models fit in memory together on a 16 GB computer, and every file type
   DocuMind supports works with them. The LLM and vision lists contain thinking models only:
   with **Thinking: Auto** (Settings), they reason first for questions that need it (analyze,
   compare, calculate, check) and answer simple lookups straight away. On 8 GB computers,
   Qwen 3.5 4B also reads the images, so only two models are needed.

The installers are not yet signed, so macOS and Windows show a warning the first time you open
DocuMind. The website explains how to open it anyway.

### Online mode (optional)

In **Settings → Online (NVIDIA)**, paste your NVIDIA API key (free from
[build.nvidia.com](https://build.nvidia.com)). DocuMind tests the key straight away; no restart is
needed. One key covers answering, image analysis and search.

## Architecture

DocuMind is a desktop app with two parts on your computer:

- **App**: the window you use, built with [Tauri 2](https://tauri.app) and React (`frontend/`).
- **Engine**: a Python program (`backend/`) that starts hidden next to the app. It reads files,
  searches and talks to the AI. It listens only on `127.0.0.1`, and only the app can use it
  (a random token, new each launch).
- **Storage**: SQLite in DocuMind's data folder (macOS `~/Library/Application Support/com.documind.app`,
  Windows `%APPDATA%\com.documind.app`, Linux `~/.local/share/com.documind.app`): passages, their
  vectors, chats, and photos kept for a second look.

The AI runs either offline through Ollama (the default) or online through NVIDIA. In the diagrams,
blue boxes run in DocuMind's engine, green ones in Ollama on your computer, amber ones at NVIDIA over
the internet, and grey is storage on your computer.

### Offline AI (default)

#### Adding a document

```mermaid
flowchart TB
  you(["You add a file"]):::person --> read["Read the file<br/>PDF, Word, Excel, PowerPoint, code, images"]:::engine
  read --> text["Text, tables, slides,<br/>chart data, code"]:::engine
  read --> ocr["Text in scans and photos<br/>Tesseract OCR"]:::engine
  read --> photo["Photo without text"]:::engine
  photo -- "photo" --> vis["Vision model<br/>Qwen 3.5 in Ollama"]:::local
  vis -- "description" --> split
  text --> split["Split into passages"]:::engine
  ocr --> split
  split -- "passages" --> emb["Embedding model<br/>nomic-embed-text in Ollama"]:::local
  emb -- "vectors" --> db[("SQLite on your computer<br/>passages, vectors, photos")]:::store
  classDef engine fill:#EAF1FF,stroke:#3A63E0,color:#0B1B3F
  classDef local fill:#E8F7EE,stroke:#1F9D55,color:#0B2E1A
  classDef cloud fill:#FFF4E0,stroke:#D98A00,color:#3D2600
  classDef store fill:#F1F3F6,stroke:#6B7280,color:#111827
  classDef person fill:#FFFFFF,stroke:#111827,color:#111827
```

1. The engine reads the file: text from PDFs and Word files, rows from spreadsheets, slides and
   the data behind their charts, code split by function.
2. Text in scans, screenshots and photos is read with Tesseract OCR. A photo with no text (a product,
   a part) is described by the vision model instead, and the photo is kept for later questions.
3. The text is split into passages of up to about 1,500 characters.
4. The embedding model turns each passage into a vector (a list of numbers that captures its meaning),
   and both are saved in SQLite.

#### Asking a question

```mermaid
flowchart TB
  you(["You ask a question"]):::person --> emb["Embedding model<br/>turns the question into a vector"]:::local
  emb --> search["Find the 15 closest passages<br/>in the documents you selected"]:::engine
  db[("SQLite<br/>passages, vectors, photos")]:::store --> search
  search --> isphoto{"Best match<br/>is a photo?"}:::engine
  isphoto -- "no" --> prompt["Prompt: passages + question<br/>+ DocuMind's rules"]:::engine
  isphoto -- "yes: add the photo" --> prompt
  prompt --> llm["LLM, also reads photos<br/>Qwen 3.5 in Ollama"]:::local
  llm --> tidy["Tidy the answer,<br/>save it in your chat"]:::engine
  tidy --> answer(["Answer"]):::person
  classDef engine fill:#EAF1FF,stroke:#3A63E0,color:#0B1B3F
  classDef local fill:#E8F7EE,stroke:#1F9D55,color:#0B2E1A
  classDef cloud fill:#FFF4E0,stroke:#D98A00,color:#3D2600
  classDef store fill:#F1F3F6,stroke:#6B7280,color:#111827
  classDef person fill:#FFFFFF,stroke:#111827,color:#111827
```

1. The question is turned into a vector by the same embedding model.
2. The engine finds the 15 passages whose vectors are closest to it, from the documents you selected.
   If you switched embedding models, older documents are re-indexed first.
3. If the best match is a photo, the vision model looks at the photo again, so it answers from what it
   sees, not only from its earlier description.
4. The passages, your question and DocuMind's rules (answer from the documents, say where the answer
   comes from) go to the LLM.
5. The answer is tidied, shown and saved in your chat history.

Qwen 3.5 both answers and reads images, so a single model stays in memory. Models that can't read
images get a separate vision model, and DocuMind loads one at a time when memory is short.

### Online AI (NVIDIA)

#### Adding a document

```mermaid
flowchart TB
  you(["You add a file"]):::person --> read["Read the file<br/>PDF, Word, Excel, PowerPoint, code, images"]:::engine
  read --> text["Text, tables, slides,<br/>chart data, code"]:::engine
  read --> ocr["Text in scans and photos<br/>Tesseract OCR"]:::engine
  read --> photo["Photo without text"]:::engine
  photo -- "photo" --> vis["NVIDIA vision model<br/>Nemotron 3.5 Super VL"]:::cloud
  vis -- "description" --> split
  text --> split["Split into passages"]:::engine
  ocr --> split
  split --> hide["Hide secrets<br/>keys, passwords, card numbers<br/>become placeholders"]:::engine
  hide -- "passages, secrets hidden" --> emb["NVIDIA embedding model<br/>Nemotron 3.5 Embed 1B"]:::cloud
  emb -- "vectors" --> db[("SQLite on your computer<br/>original passages, vectors, photos")]:::store
  split -- "original passages" --> db
  classDef engine fill:#EAF1FF,stroke:#3A63E0,color:#0B1B3F
  classDef local fill:#E8F7EE,stroke:#1F9D55,color:#0B2E1A
  classDef cloud fill:#FFF4E0,stroke:#D98A00,color:#3D2600
  classDef store fill:#F1F3F6,stroke:#6B7280,color:#111827
  classDef person fill:#FFFFFF,stroke:#111827,color:#111827
```

1. Reading, OCR and chart data happen on your computer, as with offline AI.
2. Photos without text are sent to NVIDIA's vision model to be described. The description is saved on
   your computer.
3. Before any text goes to NVIDIA, DocuMind replaces secrets with placeholders such as
   `[STRIPE_SECRET_KEY_c40097 live, ending noGM]`: API keys and tokens, private keys, passwords,
   passwords in web addresses, and card numbers. The real values never leave your computer.
4. NVIDIA's embedding model turns the passages into vectors. The vectors and the **original**
   passages are saved in SQLite on your computer.

#### Asking a question

```mermaid
flowchart TB
  you(["You ask a question"]):::person --> hideq["Hide secrets<br/>in the question"]:::engine
  hideq --> emb["NVIDIA embedding model<br/>turns the question into a vector"]:::cloud
  emb --> search["Find the 15 closest passages<br/>on your computer"]:::engine
  db[("SQLite<br/>original passages, vectors, photos")]:::store --> search
  search --> hidep["Hide secrets in the prompt<br/>the placeholder table stays here"]:::engine
  hidep --> isphoto{"Best match<br/>is a photo?"}:::engine
  isphoto -- "no" --> llm["NVIDIA LLM<br/>Nemotron 3 Ultra"]:::cloud
  isphoto -- "yes, with the photo" --> vis["NVIDIA vision model<br/>Nemotron 3.5 Super VL"]:::cloud
  llm -- "answer with placeholders" --> restore["Put the values back<br/>masked ••••4242 or full, your choice"]:::engine
  vis -- "answer with placeholders" --> restore
  restore --> tidy["Tidy the answer,<br/>save it in your chat"]:::engine
  tidy --> answer(["Answer"]):::person
  classDef engine fill:#EAF1FF,stroke:#3A63E0,color:#0B1B3F
  classDef local fill:#E8F7EE,stroke:#1F9D55,color:#0B2E1A
  classDef cloud fill:#FFF4E0,stroke:#D98A00,color:#3D2600
  classDef store fill:#F1F3F6,stroke:#6B7280,color:#111827
  classDef person fill:#FFFFFF,stroke:#111827,color:#111827
```

1. The question (secrets hidden) is turned into a vector by NVIDIA's embedding model.
2. The search happens on your computer: the 15 closest passages from the documents you selected.
3. The passages and question are sent to NVIDIA's LLM with secrets hidden. The table that links each
   placeholder to its real value stays on your computer.
4. If the best match is a photo, the photo goes to NVIDIA's vision model too, so it answers from
   what it sees.
5. The answer comes back with placeholders, and DocuMind puts the values back on your computer:
   masked (`sk_live_••••noGM`, `••••4242`) by default, or in full if you chose that in Settings.

### What leaves your computer

| | Offline AI (default) | Online AI (NVIDIA) |
|---|---|---|
| Your files | Never | Never: only text passages taken from them |
| Document text | Never | Yes, with secrets hidden |
| Your questions | Never | Yes, with secrets hidden |
| Photos without text | Never | Yes, to be described and to answer questions about them |
| Passwords, API keys, card numbers | Never | Never: replaced with placeholders first |
| Vectors, chats, settings | Stay on your computer | Stay on your computer |
| Update check | The newest version number, from GitHub | The same |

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
