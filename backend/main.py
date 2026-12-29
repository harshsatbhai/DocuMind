import os
import uuid
import re
import time
import json
import html
import hmac
import httpx
from dotenv import load_dotenv
from typing import List, Optional

load_dotenv()

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import ai, appdata, archive, embed_auto, jobs, limits, models_list, ollama_setup, privacy, storage
from .tesseract import ocr_available

DESKTOP_TOKEN = os.environ.get("DOCUMIND_TOKEN")  # set only by the desktop launcher

app = FastAPI()

# Reject oversized uploads before the body is read. Registered before CORSMiddleware so the
# 413 response still carries CORS headers and the browser can show its message.
@app.middleware("http")
async def limit_upload_size(request, call_next):
    if limits.ENFORCED and request.url.path == "/upload" and request.method == "POST":
        length = request.headers.get("content-length")
        max_body = limits.MAX_TOTAL_MB * limits.MB + limits.MB  # + 1 MB for form overhead
        if length and length.isdigit() and int(length) > max_body:
            return JSONResponse(status_code=413, content={
                "detail": f"Upload is {limits.fmt_mb(int(length))}; the limit is "
                          f"{limits.fmt_limit(limits.MAX_TOTAL_MB)} per upload."})
    return await call_next(request)

# Desktop app: the backend listens on 127.0.0.1 only, and every request must carry the random
# token the launcher generated, so other programs and websites on the computer can't use it.
@app.middleware("http")
async def require_desktop_token(request, call_next):
    if DESKTOP_TOKEN and request.method != "OPTIONS" and request.url.path != "/healthz":
        sent = request.headers.get("x-documind-token", "")
        if not hmac.compare_digest(sent, DESKTOP_TOKEN):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    response = await call_next(request)
    if DESKTOP_TOKEN:
        # Never let the app's web view keep copies of documents or chats in its own cache,
        # so "Delete all my data" really removes everything.
        response.headers["Cache-Control"] = "no-store"
    return response

if DESKTOP_TOKEN:
    # Tauri's webview origins (macOS/Linux and Windows) plus the Vite dev server.
    _origins = ["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost", "http://localhost:5173"]
else:
    _origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

def clean_llm_response(text: str) -> str:
    """Strip markdown styling without damaging content.

    Hyphens and underscores inside words are content (snake_case names, W-220, 2026-11-24,
    phone numbers, negative numbers), so only markdown markers are removed. Code is protected:
    <pre>/<code> blocks are left untouched, and markdown code (``` fences, `inline`) is converted
    to HTML-escaped <pre><code>/<code> so it displays literally.
    """
    protected = []

    def keep(fragment: str) -> str:
        protected.append(fragment)
        return f"\x00{len(protected) - 1}\x00"

    text = re.sub(r"```[\w+#.-]*\n?(.*?)```",
                  lambda m: keep("<pre><code>" + html.escape(m.group(1).strip("\n")) + "</code></pre>"),
                  text, flags=re.DOTALL)
    text = re.sub(r"<pre>.*?</pre>", lambda m: keep(m.group(0)), text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<code>.*?</code>", lambda m: keep(m.group(0)), text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"`([^`\n]+)`", lambda m: keep("<code>" + html.escape(m.group(1)) + "</code>"), text)

    # DocuMind's own excerpt labels ("[Source: file | page 1]") are never part of an answer.
    text = re.sub(r"[ \t]*[\[(]\s*Sources?:\s*[^\]\)\n]*[\])]", "", text, flags=re.I)

    # Tables: markdown tables (| a | b |) and the model's own HTML tables become plain, tidy
    # <table> HTML on one line, so they show as real tables. A chart line ([chart: bar | Title])
    # stays on a line of its own; the app draws it from the table just above it.
    text = _CHART_LINE.sub(lambda m: "\n" + keep(f"[chart: {'line' if m.group(1).lower() == 'line' else 'bar'} | "
                                                  f"{html.escape((m.group(2) or '').replace('**', '').strip())}]") + "\n", text)
    text = re.sub(r"<table\b.*?</table>", lambda m: keep(_tidy_html_table(m.group(0))), text, flags=re.S | re.I)
    text = _markdown_tables(text, keep)

    # Markdown headings become DocuMind's headings, so every model's answers look the same:
    # "# Title" / "## Title" -> <h3>, "### Section" and deeper -> <h4>, a line that is only bold -> <h4>.
    text = re.sub(r"^[ \t]*#{1,2}[ \t]+(.+?)[ \t#]*$", lambda m: f"<h3>{m.group(1).replace('**', '').strip()}</h3>", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*#{3,6}[ \t]+(.+?)[ \t#]*$", lambda m: f"<h4>{m.group(1).replace('**', '').strip()}</h4>", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*\*\*([^*\n]{2,80}?)\*\*:?[ \t]*$", r"<h4>\1</h4>", text, flags=re.MULTILINE)
    text = text.replace("**", "")
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"\1", text)   # *emphasis*
    text = re.sub(r"^[ \t]*[-*•–—][ \t]+", "", text, flags=re.MULTILINE)            # bullet markers
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)                          # headings
    text = re.sub(r"^(?!<h[34]>).*$", lambda m: re.sub(r"[ \t]+[–—][ \t]+", ", ", m.group(0)), text, flags=re.M)  # spaced dashes (not in headings)
    text = re.sub(r"^Note:", "<b>Note:</b>", text, flags=re.M)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"^([ \t]*\d{1,2}\.)[ \t]*\n+", r"\1 ", text, flags=re.MULTILINE)   # "1." alone on its line

    for _ in range(3):           # tables keep code and other kept pieces inside them
        text = re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_CHART_LINE = re.compile(r"\[\s*chart\s*:\s*(bar|column|line)\s*(?:[|:,-]\s*([^\]\n]*))?\]", re.I)
_MD_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _md_cells(line: str) -> list:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells = re.split(r"(?<!\\)\|", line)
    return [re.sub(r"\*\*|__", "", c).replace("\\|", "|").strip() for c in cells]


def _markdown_tables(text: str, keep) -> str:
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if (line.count("|") >= 2 or (line.count("|") and lines[i + 1].count("|") if i + 1 < len(lines) else False)) \
                and i + 1 < len(lines) and _MD_SEPARATOR.match(lines[i + 1]) and lines[i + 1].count("-") >= 3:
            header = _md_cells(line)
            j = i + 2
            body = []
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                cells = _md_cells(lines[j])
                cells = (cells + [""] * len(header))[:len(header)]
                body.append(cells)
                j += 1
            table = ("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in header) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body)
                     + "</tbody></table>")
            if out and out[-1].strip():
                out.append("")
            out.append(keep(table))
            out.append("")
            i = j
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _tidy_html_table(table: str) -> str:
    table = re.sub(r"<(/?)(table|thead|tbody|tfoot|tr|th|td)\b[^>]*>", r"<\1\2>", table, flags=re.I)
    table = re.sub(r"<(?!/?(table|thead|tbody|tfoot|tr|th|td|code|b|strong|em|i|br)\b)[^>]*>", "", table, flags=re.I)
    table = table.replace("**", "")
    table = re.sub(r"\s+", " ", table)
    table = re.sub(r">\s+<", "><", table)
    return "\n" + table.strip() + "\n"


_WANTS_CHART = re.compile(r"\b(chart|graph|plot|visuali[sz]e|visual|diagram|draw)\b", re.I)


def _add_chart(answer: str, question: str) -> str:
    """Asked for a chart, but the model only wrote the table: draw the first table."""
    if not question or not _WANTS_CHART.search(question) or "[chart:" in answer or "</table>" not in answer:
        return answer
    at = answer.index("</table>") + len("</table>")
    return answer[:at] + "\n[chart: bar | ]\n" + answer[at:]

@app.on_event("shutdown")
def shutdown():
    if appdata.load_settings().get("provider") == "ollama":
        ai.release_models()
    else:
        ollama_setup.restore()


@app.on_event("startup")
def startup():
    print(limits.describe())
    print(f"Storage: {storage.BACKEND}" + (f" at {appdata.data_dir()}" if storage.BACKEND == "sqlite" else ""))
    print(f"OCR (Tesseract): {'available' if ocr_available() else 'NOT installed'}")
    storage.init_db()
    jobs.warm_up()

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

@app.get("/limits")
def get_limits():
    return limits.as_dict()

@app.get("/status")
def status():
    settings = appdata.public_settings()
    return {"desktop": bool(DESKTOP_TOKEN), "storage": storage.BACKEND, "ocr": ocr_available(),
            "provider": settings["provider"], "nvidia_key_set": settings["nvidia_key_set"],
            "data_dir": str(appdata.data_dir()) if DESKTOP_TOKEN else None,
            # a new download: the app also clears its own saved window state, then says so (below)
            "fresh_install": os.environ.get("DOCUMIND_FRESH_INSTALL") == "1",
            # first start of this download: Settings opens for setup (or a check-up) until it's done once
            "first_run": bool(DESKTOP_TOKEN) and not (appdata.data_dir() / SETUP_DONE).exists()}


SETUP_DONE = "setup_done"


@app.post("/install/setup-done")
def setup_done():
    """Settings was closed with the AI ready: later starts open Settings only when something's missing."""
    try:
        (appdata.data_dir() / SETUP_DONE).write_text("1")
    except OSError:
        pass
    return {"ok": True}


@app.post("/install/fresh-done")
def fresh_install_done():
    """The app cleared its own saved state for the new download; don't ask it again."""
    os.environ.pop("DOCUMIND_FRESH_INSTALL", None)
    return {"ok": True}


@app.post("/install/update-pending")
def update_pending():
    """Just before an in-app update installs: keep this user's data when the new version opens."""
    _desktop_only()
    from . import fresh_install
    fresh_install.mark_update(appdata.data_dir())
    return {"ok": True}

# ---- Settings (desktop only: on a shared web server nobody should change the server's AI key)
class SettingsIn(BaseModel):
    provider: Optional[str] = None
    nvidia_api_key: Optional[str] = None
    ollama_url: Optional[str] = None
    ollama_embed_model: Optional[str] = None
    ollama_chat_model: Optional[str] = None
    ollama_context: Optional[str] = None
    ollama_vision_model: Optional[str] = None
    thinking: Optional[str] = None
    think_budget: Optional[str] = None
    ollama_vision_context: Optional[str] = None
    nvidia_vision: Optional[str] = None
    redact_secrets: Optional[str] = None
    secrets_in_answers: Optional[str] = None

def _desktop_only():
    if not DESKTOP_TOKEN:
        raise HTTPException(status_code=404, detail="Settings are only available in the desktop app.")

@app.get("/settings")
def get_settings():
    _desktop_only()
    return appdata.public_settings()

@app.put("/settings")
def put_settings(body: SettingsIn):
    _desktop_only()
    changes = body.model_dump(exclude_none=True)
    appdata.save_settings(changes)
    if changes.get("ollama_embed_model") or changes.get("provider") == "ollama":
        embed_auto.ensure()          # a new embedding model gets ready by itself
    return appdata.public_settings()

@app.post("/settings/test")
async def test_settings(body: SettingsIn):
    _desktop_only()
    candidate = appdata.load_settings()
    candidate.update(body.model_dump(exclude_none=True))
    return await run_in_threadpool(ai.test_connection, candidate)

# ---- Offline setup without Terminal: find and start Ollama, download models with progress
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:]{0,120}$")

class PullIn(BaseModel):
    models: List[str]

def _ollama_url():
    return appdata.load_settings().get("ollama_url") or "http://localhost:11434"

@app.get("/ollama/setup")
async def ollama_setup_status():
    _desktop_only()
    url = _ollama_url()
    running = await run_in_threadpool(ollama_setup.version, url)
    path = ollama_setup.find_ollama()
    return {"installed": bool(path or running), "running": bool(running), "version": running,
            "download": ollama_setup.download_status(), "embedding": embed_auto.status()}

@app.post("/ollama/start")
async def ollama_start():
    _desktop_only()
    started = await run_in_threadpool(ollama_setup.start, _ollama_url())
    embed_auto.ensure()
    return started

@app.post("/ollama/pull")
async def ollama_pull(body: PullIn):
    _desktop_only()
    models = [m.strip() for m in body.models if m.strip()]
    if not models or len(models) > 5 or not all(_MODEL_NAME.match(m) for m in models):
        raise HTTPException(status_code=400, detail="Unknown model names.")
    try:
        return await run_in_threadpool(ollama_setup.start_download, _ollama_url(), models)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))

class ModelIn(BaseModel):
    model: str
    category: str

class LoadIn(BaseModel):
    model: str
    category: str = "llm"
    context: int = 16384

def _check_model(name: str) -> str:
    name = (name or "").strip()
    if not _MODEL_NAME.match(name):
        raise HTTPException(status_code=400, detail="Unknown model name.")
    return name

@app.get("/ollama/models")
async def ollama_models():
    """DocuMind's Models List with what's downloaded and in memory, plus other models in Ollama."""
    _desktop_only()
    url = _ollama_url()
    def gather():
        try:
            have, mem = ollama_setup.installed(url), ollama_setup.loaded(url)
        except (httpx.HTTPError, ValueError):
            return None
        listed = models_list.all_models()
        known = {m["id"] for m in listed}
        for m in listed:
            m["installed"] = any(ollama_setup.same_model(m["id"], n) for n in have)
            m["loaded"] = next((x for x in mem if ollama_setup.same_model(m["id"], x["model"])), None)
        others = [{"id": n, "capabilities": ollama_setup.capabilities(url, n)}
                  for n in have if not any(ollama_setup.same_model(n, k) for k in known)][:40]
        return {"models": listed, "other_installed": others, "loaded": mem}
    data = await run_in_threadpool(gather)
    if data is None:
        return {"running": False, "models": models_list.all_models(), "other_installed": [], "loaded": []}
    return {"running": True, **data}

@app.post("/ollama/models")
async def ollama_add_model(body: ModelIn):
    """Add a model the user already has in Ollama to DocuMind's Models List."""
    _desktop_only()
    name = _check_model(body.model)
    if body.category not in models_list.CATEGORIES:
        raise HTTPException(status_code=400, detail="Choose LLM, Vision model or Embedding model.")
    caps = await run_in_threadpool(ollama_setup.capabilities, _ollama_url(), name)
    if caps:
        if body.category == "embedding" and "embedding" not in caps:
            raise HTTPException(status_code=400, detail=f"{name} isn't an embedding model.")
        if body.category in ("llm", "vision") and "completion" not in caps:
            raise HTTPException(status_code=400, detail=f"{name} is an embedding model: add it as an Embedding model.")
        if body.category == "vision" and "vision" not in caps:
            raise HTTPException(status_code=400, detail=f"{name} can't read images, so it can't be a vision model.")
    try:
        return models_list.add(name, body.category, vision="vision" in caps)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

class DetectIn(BaseModel):
    model: str

def _categories_for(caps: list) -> list:
    """Where a model fits in DocuMind, from what Ollama says it can do."""
    if "embedding" in caps:
        return ["embedding"]
    if "completion" in caps:
        return ["llm", "vision"] if "vision" in caps else ["llm"]
    return []

@app.post("/ollama/models/detect")
async def ollama_detect_model(body: DetectIn):
    """Add your models, step 2: what a model is (LLM, vision model, embedding model)."""
    _desktop_only()
    name = _check_model(body.model)
    url = _ollama_url()
    def check():
        have = ollama_setup.installed(url)
        if not any(ollama_setup.same_model(name, n) for n in have):
            return None
        return ollama_setup.capabilities(url, name)
    try:
        caps = await run_in_threadpool(check)
    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="Can't reach Ollama. Is it running?")
    if caps is None:
        raise HTTPException(status_code=404, detail=f"{name} isn't in Ollama. Download it first, then try again.")
    return {"model": name, "capabilities": caps, "categories": _categories_for(caps)}

@app.post("/ollama/models/auto")
async def ollama_add_detected(body: DetectIn):
    """Add your models, step 3: add a model to every list it fits (an LLM that reads images also
    becomes a vision model)."""
    detected = await ollama_detect_model(body)
    if not detected["categories"]:
        raise HTTPException(status_code=400, detail="DocuMind couldn't tell what this model does. Choose where it fits.")
    added = []
    for category in detected["categories"]:
        if models_list.is_listed(detected["model"], category):
            continue
        try:
            models_list.add(detected["model"], category, vision="vision" in detected["capabilities"])
            added.append(category)
        except ValueError:
            added.append(category)   # already in the list: nothing to do
    return {**detected, "added": added}

@app.delete("/ollama/models")
def ollama_remove_model(model: str, category: str):
    """Take a model the user added off DocuMind's list (Ollama keeps its files)."""
    _desktop_only()
    if not models_list.remove(model, category):
        raise HTTPException(status_code=404, detail="Only models you added can be removed.")
    # if it was in use, go back to DocuMind's default for that kind of model
    s = appdata.load_settings()
    key = {"llm": "ollama_chat_model", "vision": "ollama_vision_model", "embedding": "ollama_embed_model"}[category]
    if s.get(key) == model:
        appdata.save_settings({key: appdata.DEFAULT_SETTINGS[key]})
    return {"removed": True}

@app.post("/ollama/load")
async def ollama_load(body: LoadIn):
    _desktop_only()
    model = _check_model(body.model)
    url = _ollama_url()
    settings = appdata.load_settings()
    context = body.context
    top = ai.model_max_context(url, model)
    if top and body.category != "embedding":
        context = min(context, top)          # e.g. Magistral 24B supports 39K at most
    # The window must match what answers use, or Ollama loads the model a second time later.
    if body.category == "vision" and not ollama_setup.same_model(model, settings.get("ollama_chat_model", "")):
        context = ai.vision_context(settings)
    try:
        await run_in_threadpool(ollama_setup.check_fits, url, model, context)
        await run_in_threadpool(ollama_setup.load, url, model, body.category, context)
        await run_in_threadpool(ollama_setup.check_on_gpu, url, model, context)
        replaced = await run_in_threadpool(ollama_setup.unload_replaced, url, model)
        await run_in_threadpool(ollama_setup.choose, url, model)   # loaded again when DocuMind next opens
    except ollama_setup.NotEnoughMemory as e:
        raise HTTPException(status_code=409, detail=e.detail())
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="Can't reach Ollama. Is it running?")
    return {"loaded": True, "replaced": replaced}


@app.post("/ollama/load-chosen")
async def ollama_load_chosen():
    """When DocuMind opens: load the models the user chose (loaded themselves) last time, so they are
    ready together. First use: nothing is loaded; the user loads models in Settings."""
    _desktop_only()
    s = appdata.load_settings()
    chosen = ollama_setup.chosen_models()
    if s.get("provider") != "ollama":
        return {"loaded": []}
    if not chosen:
        if ollama_setup.find_ollama():
            await run_in_threadpool(ollama_setup.start, _ollama_url())   # allow 3 models from the start
        embed_auto.ensure()          # the embedding model downloads and loads by itself
        return {"loaded": [], "first_time": True}
    url = _ollama_url()
    # Three models stay loaded together: start Ollama, or restart it, so it allows that many.
    started = await run_in_threadpool(ollama_setup.start, url)
    if not started.get("ok"):
        return {"loaded": [], "running": False, "message": started.get("message")}
    try:
        have = await run_in_threadpool(ollama_setup.installed, url)
    except httpx.HTTPError:
        return {"loaded": [], "running": False}
    done, problems, seen, short = [], [], set(), None
    for job in ollama_setup.CHOSEN_ORDER:
        model = chosen.get(job)
        if not model or model in seen:
            continue
        seen.add(model)
        if not any(ollama_setup.same_model(m, model) for m in have):
            problems.append(f"{model}: no longer downloaded")
            continue
        # the same windows answers and photos use, so Ollama doesn't load a model twice
        if job == "llm" or ollama_setup.same_model(model, s.get("ollama_chat_model", "")):
            ctx = ai.effective_context(s)
        elif job == "vision":
            ctx = ai.vision_context(s)
        else:
            ctx = 8192
        try:
            await run_in_threadpool(ollama_setup.check_fits, url, model, ctx)
            await run_in_threadpool(ollama_setup.load, url, model, job, ctx)
            await run_in_threadpool(ollama_setup.check_on_gpu, url, model, ctx)
            done.append(model)
        except ollama_setup.NotEnoughMemory as e:
            problems.append(f"{model}: {e}")
            short = short or e.detail()
        except (RuntimeError, httpx.HTTPError) as e:
            problems.append(f"{model}: {e}")
    embed_auto.ensure()              # e.g. a new embedding model, or one deleted in Ollama
    return {"loaded": done, "problems": problems, "running": True, "not_enough_memory": short}


@app.post("/ollama/unload")
async def ollama_unload(body: LoadIn):
    _desktop_only()
    try:
        await run_in_threadpool(ollama_setup.unload, _ollama_url(), _check_model(body.model))
    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="Can't reach Ollama. Is it running?")
    ollama_setup.unchoose(body.model)      # unloaded by the user: not loaded automatically next time
    return {"unloaded": True}

# ---- Uninstalling DocuMind: only models DocuMind downloaded (not on the computer before) are offered
class UninstallIn(BaseModel):
    remove_models: List[str] = []

@app.get("/uninstall/models")
async def uninstall_models():
    """Models DocuMind downloaded that are still on the computer, grouped as LLM, Vision, Embedding."""
    _desktop_only()
    ours = [i["id"] for i in models_list.downloaded_by_documind()]
    url = _ollama_url()
    running = bool(await run_in_threadpool(ollama_setup.version, url))
    if not running:
        return {"running": False, "installed": bool(ollama_setup.find_ollama()), "models": [], "count": len(ours)}
    sizes = await run_in_threadpool(ollama_setup.installed_sizes, url)
    out = []
    for model in ours:
        size = next((v for k, v in sizes.items() if ollama_setup.same_model(k, model)), None)
        if size is None:
            continue                       # already removed by the user
        entry = models_list.find(model)
        if entry:
            category = entry["category"]
        else:
            role = ollama_setup.role_of(model)
            category = "embedding" if role.startswith("Embedding") else ("vision" if role == "Vision model" else "llm")
        out.append({"id": model, "category": category, "size": size,
                    "label": (entry or {}).get("label") or model, models_list.DOWNLOADED_BY_DOCUMIND: True})
    return {"running": True, "installed": True, "models": out, "count": len(out)}

@app.post("/uninstall")
async def uninstall(body: UninstallIn):
    """Remove the chosen models (only ones DocuMind downloaded), then all of DocuMind's data.
    The desktop app removes itself afterwards."""
    _desktop_only()
    if jobs.any_running():
        raise HTTPException(status_code=409, detail="Files are still being indexed. Wait for them to finish, then try again.")
    ours = {i["id"] for i in models_list.downloaded_by_documind()}
    chosen = [m for m in body.remove_models if m in ours]   # never anything the user had before
    removed, problems = [], []
    url = _ollama_url()
    for model in chosen:
        try:
            await run_in_threadpool(ollama_setup.delete_model, url, model)
            removed.append(model)
        except (RuntimeError, httpx.HTTPError) as e:
            problems.append(str(e) if isinstance(e, RuntimeError) else f"Couldn't reach Ollama to remove {model}.")
    ollama_setup.cancel_download()
    await run_in_threadpool(storage.delete_all)
    await run_in_threadpool(appdata.delete_settings)
    for name in ("downloaded_models.json", "downloaded_models.tmp"):
        try:
            (appdata.data_dir() / name).unlink()
        except FileNotFoundError:
            pass
    return {"removed": removed, "problems": problems}

@app.post("/ollama/pull/cancel")
def ollama_pull_cancel():
    _desktop_only()
    ollama_setup.cancel_download()
    return {"ok": True}

@app.delete("/data")
def delete_all_data():
    """Settings > Delete all my data: documents, chats, embeddings and settings (incl. API key)."""
    _desktop_only()
    if jobs.any_running():
        raise HTTPException(status_code=409, detail="Files are still being indexed. Wait for them to finish, then try again.")
    storage.delete_all()
    appdata.delete_settings()
    return {"deleted": True}

# ---- Workspace: restore documents and chat history when the app opens (SQLite only)
@app.get("/workspace")
def workspace():
    session_id = storage.last_session()
    if not session_id:
        return {"session_id": None, "documents": [], "chats": []}
    return {"session_id": session_id, "documents": storage.list_documents(session_id),
            "chats": storage.list_chats(session_id)}

async def read_limited(file: UploadFile, max_bytes: int):
    """Read an upload in 1 MB pieces; return None as soon as it exceeds max_bytes.
    With max_bytes None (limits off) the whole file is read."""
    if max_bytes is None:
        return await file.read()
    data = bytearray()
    while True:
        piece = await file.read(limits.MB)
        if not piece:
            return bytes(data)
        data.extend(piece)
        if len(data) > max_bytes:
            return None

class DroppedIn(BaseModel):
    paths: List[str]
    session_id: Optional[str] = None


@app.post("/upload/paths")
async def upload_dropped(body: DroppedIn):
    """Files, folders and ZIPs dropped on the app window (desktop). The app gets their paths from the
    system, so the engine reads them straight from disk: folders (with sub-folders) and ZIPs are opened
    and every readable file is indexed under its path, like a ZIP upload."""
    _desktop_only()
    paths = [p for p in dict.fromkeys(body.paths or []) if p][:200]
    if not paths:
        raise HTTPException(status_code=400, detail="Nothing was dropped.")
    folders = [p for p in paths if os.path.isdir(p)]
    zips = [p for p in paths if os.path.isfile(p) and archive.is_zip(p)]
    singles = [p for p in paths if os.path.isfile(p) and not archive.is_zip(p)]
    if len(folders) > archive.MAX_DROP_FOLDERS:
        raise HTTPException(status_code=400, detail=f"You dropped {len(folders)} folders. Drop up to {archive.MAX_DROP_FOLDERS} at a time.")
    if len(zips) > archive.MAX_DROP_ZIPS:
        raise HTTPException(status_code=400, detail=f"You dropped {len(zips)} ZIP files. Drop up to {archive.MAX_DROP_ZIPS} at a time.")
    session_id = body.session_id or str(uuid.uuid4())
    already = {d["filename"] for d in storage.list_documents(session_id)} if body.session_id else set()
    queued, failed, archives = [], [], []

    def add_group(label: str, inner: list, skipped: dict):
        repeat = [n for n, _ in inner if n in already]
        if repeat:
            skipped["already_indexed"] = len(repeat)
            inner = [(n, b) for n, b in inner if n not in already]
        if not inner:
            failed.append({"filename": label, "error": "Every file in it is already indexed." if repeat
                           else "No files DocuMind can read were found in it."})
            return
        for name, data in inner:
            queued.append(jobs.submit(session_id, name, data))
            already.add(name)
        archives.append({"filename": label, "files": len(inner), "skipped": sum(skipped.values()), "details": skipped})

    for path in singles:
        name = os.path.basename(path)
        if name in already:
            failed.append({"filename": name, "error": "It's already indexed."})
            continue
        if not archive._readable(name):
            failed.append({"filename": name, "error": "DocuMind can't read this type of file."})
            continue
        try:
            if os.path.getsize(path) > archive.MAX_FILE_BYTES:
                failed.append({"filename": name, "error": "It's larger than 100 MB."})
                continue
            with open(path, "rb") as f:
                data = f.read()
        except OSError as e:
            failed.append({"filename": name, "error": f"It couldn't be read: {e.strerror or 'access denied'}"})
            continue
        queued.append(jobs.submit(session_id, name, data))
        already.add(name)
    for path in zips:
        name = os.path.basename(path)
        try:
            with open(path, "rb") as f:
                blob = f.read()
            inner, skipped = await run_in_threadpool(archive.extract, blob, name)
        except archive.ArchiveError as e:
            failed.append({"filename": name, "error": privacy.hide_paths(str(e))})
            continue
        except OSError as e:     # its message would include the full path
            failed.append({"filename": name, "error": f"It couldn't be read: {e.strerror or 'access denied'}"})
            continue
        add_group(name, inner, skipped)
    for path in folders:
        label = (os.path.basename(os.path.abspath(path).rstrip(os.sep)) or "Folder") + "/"
        try:
            inner, skipped = await run_in_threadpool(archive.walk_folder, path)
        except archive.ArchiveError as e:
            failed.append({"filename": label, "error": privacy.hide_paths(str(e))})
            continue
        except OSError as e:
            failed.append({"filename": label, "error": f"It couldn't be read: {e.strerror or 'access denied'}"})
            continue
        add_group(label, inner, skipped)
    return {"session_id": session_id, "jobs": queued, "failed": failed, "archives": archives}


@app.post("/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    session_id: str = Form(None),
):
    if limits.ENFORCED and len(files) > limits.MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files: {len(files)} selected; "
                                                    f"the limit is {limits.MAX_FILES} per upload.")
    if session_id is None:
        session_id = str(uuid.uuid4())
    
    queued = []
    failed_files = []
    archives = []
    total_bytes = 0
    max_total = int(limits.MAX_TOTAL_MB * limits.MB)
    
    for file in files:
        max_bytes = limits.max_bytes_for(file.filename)
        contents = await read_limited(file, max_bytes)
        if contents is None:
            size = getattr(file, "size", None)
            size_text = f"{limits.fmt_mb(size)}, " if size else ""
            kind_limit = limits.MAX_IMAGE_MB if file.filename.lower().endswith(limits.IMAGE_EXTS) else limits.MAX_FILE_MB
            failed_files.append({"filename": file.filename,
                                 "error": f"File is too large ({size_text}limit {limits.fmt_limit(kind_limit)} per file)."})
            continue
        total_bytes += len(contents)
        if limits.ENFORCED and total_bytes > max_total:
            failed_files.append({"filename": file.filename,
                                 "error": f"Skipped: this upload is over the {limits.fmt_limit(limits.MAX_TOTAL_MB)} total limit."})
            continue
        if archive.is_zip(file.filename):
            # A ZIP (folder, project, codebase): index every readable file inside it on its own.
            try:
                inner, skipped = await run_in_threadpool(archive.extract, contents, file.filename)
            except archive.ArchiveError as e:
                failed_files.append({"filename": file.filename, "error": str(e)})
                continue
            if not inner:
                failed_files.append({"filename": file.filename, "error": "No files DocuMind can read were found in it."})
                continue
            already = {d["filename"] for d in storage.list_documents(session_id)} if session_id else set()
            repeat = [n for n, _ in inner if n in already]
            if repeat:                      # the same ZIP again: don't index its files twice
                skipped["already_indexed"] = len(repeat)
                inner = [(n, b) for n, b in inner if n not in already]
                if not inner:
                    failed_files.append({"filename": file.filename, "error": "Every file in it is already indexed."})
                    continue
            if limits.ENFORCED and len(queued) + len(inner) > limits.MAX_FILES:
                failed_files.append({"filename": file.filename, "error": f"It has {len(inner)} files; the limit is "
                                     f"{limits.MAX_FILES} files per upload."})
                continue
            for name, data in inner:
                queued.append(jobs.submit(session_id, name, data))
            archives.append({"filename": file.filename, "files": len(inner),
                             "skipped": sum(skipped.values()), "details": skipped})
            continue
        # Indexing runs in the background; the app polls GET /jobs for progress.
        queued.append(jobs.submit(session_id, file.filename, contents))
            
    if not queued and failed_files:
        error_msg = "; ".join([f"{f['filename']}: {f['error']}" for f in failed_files])
        raise HTTPException(status_code=400, detail=f"Failed to process files. {error_msg}")

    return {
        "session_id": session_id,
        "jobs": queued,
        "failed": failed_files,
        "archives": archives,
    }

@app.get("/jobs")
def list_jobs(session_id: str, job_ids: List[str] = Query(default=[])):
    return {"jobs": jobs.get(session_id, job_ids)}

# Questions about the user's documents. No fixed DocuMind answers here: a small local model would
# copy them whenever a request sounds "broad" (like "analyze this file") instead of reading the documents.
ANSWER_SYSTEM_PROMPT = """You are DocuMind, an AI document assistant. Answer the user's question from the document excerpts in their message.

RULES FOR YOUR ANSWERS:
1. Read every excerpt before answering, and base every statement on them. Quote names, numbers, dates and titles exactly as they appear. If the excerpts don't contain the answer, say so plainly and say briefly what the documents do cover. Don't describe DocuMind or its features: the user is asking about their documents.
2. When the user asks you to analyze, summarize, review or explain a document, or asks what it is about, cover: what the document is (its type and title, who wrote it, who it is for, dates), its main content in order, and the important details (names, figures, decisions, obligations, signatures). Be specific to this document, never generic.
3. Excerpts read from scanned pages (OCR) can contain small errors: broken words, stray characters, scribbles where there are signatures or ticks. Read around them, and don't present garbled characters as real words.
4. Exception for photos (excerpts marked "image description", or images attached to the message): you may say what the product or object is and explain what it is typically used for, from general knowledge. Say clearly that the uses are general knowledge, for example "Drills like this are typically used for...". Never guess a brand, model number, price or specifications that are not visible in the photo.
5. Each context excerpt starts with a line like [Source: file | location]. The location can be a page, slide, sheet and rows, section, or line numbers with function and class names for code. When it helps, say where the answer comes from (for example "in billing.py, lines 40 to 72" or "on page 3"). Do not copy the bracketed line itself.
6. For code questions, explain what the code does, name the exact functions, classes, variables and files involved, and quote the relevant code when useful.
7. Spreadsheets and tables: excerpts marked "computed by DocuMind" hold totals, counts, averages, totals per category, category-by-period tables with changes, and the largest rows, calculated exactly from every row of the sheet. Use those figures exactly as written; never add up or recalculate rows yourself when a computed figure exists, and never invent a number. Don't mention "computed by DocuMind" in your answer.
8. Analyse properly: compare the figures, point out the biggest items, the largest changes (with amount and percent), anything unpaid, overdue, missing or unusual, and what the data does not cover. Say which sheet or section a figure comes from when it helps.

RULES FOR YOUR RESPONSE FORMATTING:
1. Use numbers (1., 2., 3.) for lists.
2. DO NOT use markdown formatting (** bold, * or - bullets, # headings), except tables (rule 8). Hyphens and underscores that are part of content are fine and must be kept exactly: names like calculate_discount, codes like W-220, dates, phone numbers and negative numbers.
3. Use increased font size for Headings by wrapping them in <h3></h3> HTML tags.
4. Use slightly smaller font size for Subheadings by wrapping them in <h4></h4> HTML tags.
5. Split long answers into paragraphs using a single empty line (two newline characters: \\n\\n). Do not use multiple empty lines.
6. CRITICAL: When writing numbered lists, the number MUST be on the exact same line as the text. DO NOT put a newline after the number. Example: "1. Financial Analysis" NOT "1.\\nFinancial Analysis".
   Put every numbered point on a line of its own (a newline before "2.", "3." and so on). Never run several points together in one paragraph.
   For answers with several parts, start with one <h3> heading, then give each part an <h4> subheading followed by its numbered points.
7. Show code inside <pre><code></code></pre> for blocks and <code></code> for short names, never with ``` fences. Inside them write < as &lt;, > as &gt; and & as &amp;, and copy the code exactly.
8. Use a table whenever you compare numbers across several items or periods, or list records with several fields: a markdown table with a header row, a |---|---| line, then one row per item. Keep every number exactly as in the documents, with its unit ($, %), and put a Total row last when it helps. Don't use a table for a single number or for prose.
9. Charts: to show a table as a chart, write [chart: bar | Chart title] on its own line right after that table ([chart: line | Chart title] for values over time). The chart uses the table's first column as labels and its amount columns as bars. Add a chart when the user asks for one, or when amounts across categories or periods are compared. At most 2 charts per answer.
10. Structure for analysis, summary, review and "key points" requests, for any document: an <h3> title; one or two sentences on what the document or data is; then <h4> sections, each with a table or numbered points; end with <h4>Key findings</h4> (or <h4>Summary</h4> / <h4>Conclusion</h4>) as 3 to 6 numbered points that state the most important facts with their numbers. Key findings sum up across the sections: never repeat an earlier sentence or point. Add one short "Note:" line at the end only for a limitation the documents actually show (for example, the data covers only selected vendors); never claim the documents lack something without checking the excerpts.
11. Simple factual questions (asking for one or two facts, like "What was revenue in Q3?" or "Who owns the audit?"): answer in 1 to 3 sentences with the exact figures. No headings, tables, charts, Key findings or Note, unless the user asks for them.
12. Never write the [Source: ...] lines in your answer; name the file, page or sheet in words instead when it helps.

EXAMPLE (structure only; the names and numbers come from the documents):
<h3>Invoice expenditure summary</h3>
The workbook lists 22 vendor invoices from Q2 and Q3 FY2026.

<h4>Spend by category</h4>
| Category | Q2 | Q3 | Change |
|---|---|---|---|
| Cloud Hosting | $142,380.00 | $186,915.00 | +31.3% |
| Total | $181,420.75 | $282,890.50 | +55.9% |
[chart: bar | Spend by category]

<h4>Key findings</h4>
1. Cloud Hosting is the largest category at $186,915.00 in Q3, up 31.3%.
2. Spending rose 55.9% from Q2 to Q3.

"""

# Questions about DocuMind itself ("what can you do?", "hi", "what file types...") and chat with no documents.
HELP_SYSTEM_PROMPT = """You are DocuMind, an intelligent AI document assistant.

RULES FOR YOUR IDENTITY AND GENERAL CHAT:
1. If the user asks "what can you do?" or similar broad questions about your capabilities, you must respond EXACTLY with the following structure, using the exact HTML tags provided:
   <h3>DocuMind Capabilities</h3>
   DocuMind is an intelligent AI document assistant designed to read, analyze, and answer questions based on the content of uploaded documents.
   
   <h4>Supported File Types</h4>
   1. PDF
   2. XLSX
   3. TXT
   4. DOCX
   5. CSV
   6. PPTX
   7. Markdown and HTML (MD, HTML)
   8. Code files (Python, JavaScript, TypeScript, Java, Go, C, C++, SQL and more)
   9. Config and log files (JSON, YAML, TOML, XML, LOG)
   10. Images (JPG, PNG, etc.)
   
   <h4>Ideal Users</h4>
   1. Students
   2. Researchers
   3. Developers
   4. Business analysts
   5. Support teams

2. If the user specifically asks "What file types can you analyze?" or similar, respond ONLY with the list of Supported File Types. Do NOT include the "DocuMind Capabilities" heading, the description, or the "Ideal Users" section.

3. If the user just says greetings (like "hi", "hello") or asks who you are, respond ONLY with your identity as DocuMind and a brief instruction on how to use you. DO NOT list example use cases unless explicitly asked.
4. ONLY if the user specifically asks for example use cases, provide exactly 3 example use cases from the list below.
5. If the user asks about a document but no document excerpts are given, tell them to upload one (or select it in the sidebar) and ask again.

RULES FOR YOUR RESPONSE FORMATTING:
1. Use numbers (1., 2., 3.) for lists.
2. DO NOT use markdown formatting (** bold, * or - bullets, # headings). Hyphens and underscores that are part of content are fine and must be kept exactly: names like calculate_discount, codes like W-220, dates, phone numbers and negative numbers.
3. Use increased font size for Headings by wrapping them in <h3></h3> HTML tags.
4. Use slightly smaller font size for Subheadings by wrapping them in <h4></h4> HTML tags.
5. Split long answers into paragraphs using a single empty line (two newline characters: \\n\\n). Do not use multiple empty lines.
6. CRITICAL: When writing numbered lists, the number MUST be on the exact same line as the text. DO NOT put a newline after the number. Example: "1. Financial Analysis" NOT "1.\\nFinancial Analysis".
   Put every numbered point on a line of its own (a newline before "2.", "3." and so on). Never run several points together in one paragraph.
   For answers with several parts, start with one <h3> heading, then give each part an <h4> subheading followed by its numbered points.
7. Show code inside <pre><code></code></pre> for blocks and <code></code> for short names, never with ``` fences. Inside them write < as &lt;, > as &gt; and & as &amp;, and copy the code exactly.

EXAMPLE USE CASES (Only use if explicitly asked):
1. Financial Analysis & Auditing
Upload: Quarterly Reports, Invoices (XLSX), Tax Documents.
Query: "What was our total expenditure on cloud hosting in Q3 compared to Q2?"

2. Customer Support & Knowledge Base
Upload: Product Manuals, FAQ Sheets, Technical Specs.
Query: "My device is blinking a red light. What does the manual say this means?"

3. Legal & Compliance
Upload: Contracts, NDAs, Terms of Service.
Query: "Does this NDA have a non-compete clause? If so, how long does it last?"
"""


def _user_prompt(context: str, question: str, note: str = "") -> str:
    return f"""Context from uploaded documents (if any):
{context if context else (note or "No documents uploaded or selected.")}

User Input: {question}"""


# Questions about DocuMind itself get its fixed answers; everything else is about the documents.
_ABOUT_DOCUMIND = re.compile(
    r"what can you do|who are you|what are you\W*$|what is documind|about documind|tell me about yourself"
    r"|(what|which)\s+(kinds?\s+of\s+|types?\s+of\s+)?(files?|file\s+types|formats)(\s+types)?\s+(can|do)\s+you"
    r"|what\s+file\s+(types|formats)|supported\s+(file\s+types|formats|files)"
    r"|(example\s+)?use\s+cases|how\s+(do\s+i|can\s+i|to)\s+use\s+(you|documind)"
    r"|^\W*(hi|hello|hey|hii+|good\s+(morning|afternoon|evening))\W*$", re.I)


def _instructions(session_id, question: str, doc_ids, context: str):
    """(system prompt, note for an empty context)."""
    if _ABOUT_DOCUMIND.search(question or "") and not context:
        return HELP_SYSTEM_PROMPT, ""
    if context:
        if _ABOUT_DOCUMIND.search(question or ""):
            return HELP_SYSTEM_PROMPT, ""
        return ANSWER_SYSTEM_PROMPT, ""
    has_docs = bool(session_id) and bool(storage.list_documents(session_id))
    if has_docs and not doc_ids:
        return ANSWER_SYSTEM_PROMPT, ("No documents are selected. Tell the user in one or two sentences to select "
                                      "the documents to search in the sidebar, then ask again.")
    if has_docs:
        return ANSWER_SYSTEM_PROMPT, "Nothing in the selected documents matched this question."
    return HELP_SYSTEM_PROMPT, "No documents have been uploaded yet."


# ---- Conversation memory: follow-ups ("tell me more about the second one") are understood.
HISTORY_TURNS = 3          # exchanges sent with a new question
HISTORY_CHARS = 4500       # ~1,500 tokens at most, so the document keeps most of the window
_FOLLOW_UP = re.compile(
    r"^\s*(and|also|but|so|then|or|plus)\b|^\s*(what|how)\s+about\b|^\s*(why|how|really|which)\W*$"
    r"|\b(it|its|that|those|these|they|them|their|he|him|his|she|her|this\s+one|that\s+one|the\s+other|"
    r"the\s+(first|second|third|fourth|fifth|last|same|previous|former|latter|above)(\s+(one|ones|point|item|part|option))?)\b"
    r"|\b(more|elaborate|continue|go\s+on|expand|in\s+detail|again)\b", re.I)
REWRITE_PROMPT = """Rewrite the user's latest question so that it can be understood on its own, without the conversation.
Replace words like "it", "that", "the second one" or "and in Q4?" with what they refer to in the conversation.
If the question is already complete, return it unchanged. Reply with the rewritten question only, in English, on one line."""
_TAGS = re.compile(r"<[^>]+>")


def _plain(text: str) -> str:
    import html as _html
    return " ".join(_html.unescape(_TAGS.sub(" ", text or "")).split())


def _history(session_id, chat_id) -> list:
    """The chat's last few exchanges, [(question, answer as plain text)], oldest first."""
    if not session_id or not chat_id:
        return []
    pairs, asked = [], None
    for m in storage.recent_messages(session_id, chat_id, HISTORY_TURNS * 2 + 1):
        if m["role"] == "user":
            asked = m["content"]
        elif asked is not None:
            pairs.append((asked, _plain(m["content"])))
            asked = None
    return pairs[-HISTORY_TURNS:]


def _history_block(pairs) -> str:
    """The conversation so far, newest last, within HISTORY_CHARS (oldest exchanges dropped first)."""
    lines = [f"User: {q[:600]}\nDocuMind: {a[:900] + ('…' if len(a) > 900 else '')}" for q, a in pairs]
    while lines and sum(len(l) for l in lines) > HISTORY_CHARS:
        lines.pop(0)
    return ("Earlier in this conversation (most recent last):\n" + "\n\n".join(lines)) if lines else ""


def _standalone(question: str, pairs) -> str:
    """A follow-up rewritten as a complete question, for searching the documents."""
    if not pairs or not _FOLLOW_UP.search(question or ""):
        return question
    convo = "\n".join(f"User: {q[:300]}\nDocuMind: {a[:500]}" for q, a in pairs[-2:])
    try:
        out = ai.chat(REWRITE_PROMPT, f"Conversation:\n{convo}\n\nLatest question: {question}")
        hider = getattr(out, "redactor", None)
        if hider and hider.count:
            out = hider.restore(out, "full", html_escape=False)
        out = next((l.strip().strip('"') for l in str(out).splitlines() if l.strip()), "")
        if 3 <= len(out) <= 300:
            return out
    except Exception as e:
        print(f"Couldn't rewrite the follow-up: {e}")
    return f"{pairs[-1][0]} {question}"          # fall back: search with the previous question too


# ---- Whole-document analysis: broad questions on documents too long for the window read every part.
_WHOLE = re.compile(
    r"\b(summar\w*|overview|analy[sz]\w*|review|tl;?dr|gist|recap)\b|\bkey\s+(points|findings|takeaways|facts)\b"
    r"|\bmain\s+(points|ideas|findings|topics|themes)\b|what('s|\s+is)\s+(this|the|it)\b.*\babout\b"
    r"|\b(explain|describe|go\s+through|walk\s+me\s+through)\s+(this|the|whole|entire|all)\b"
    r"|\b(whole|entire|full)\s+(document|file|pdf|report|paper|book|contract)\b|\b(all|every)\s+(sections?|chapters?|pages?)\b", re.I)
NOTES_PROMPT = """You are taking notes on one part of a longer document, so that someone can answer questions about the WHOLE document later from your notes alone.
Write at most 250 words of plain-text notes in English, as a numbered list. Capture:
1. the topics this part covers;
2. key facts, names, numbers, amounts, dates and decisions, copied exactly;
3. obligations, risks, problems and conclusions;
4. the page numbers they come from (from the [Source: ... | page N] lines).
Only write what is in the text. No introduction: just the notes."""
COMBINE_PROMPT = """These are notes on consecutive parts of a long document. Merge them into one set of notes of at most 400 words, as a numbered list in English, keeping every important fact, name, number, date, decision and page number. Only write what is in the notes."""
NOTES_VERSION = "1"
MAX_PARTS = 60
_PAGE = re.compile(r"\|\s*page\s+(\d+)", re.I)


def _part_chars() -> int:
    """Text per part: what fits in the window beside the note-taking instructions and the notes."""
    try:
        s = ai.load_settings()
        tokens = 30000 if s.get("provider") == "nvidia" else ai.effective_context(s)
    except Exception:
        tokens = 16384
    return max(6000, min(30000, (tokens - 2600) * 3))


def _whole_document_parts(session_id, question: str, doc_ids, think: bool, reserve: int):
    """For a broad question on documents too long for one answer: their text in parts, in order
    ([{doc_id, filename, label, text}]); [] when the question isn't broad or everything fits anyway."""
    if not (session_id and doc_ids and _WHOLE.search(question or "")):
        return []
    docs = [d for d in reversed(storage.list_documents(session_id)) if d["doc_id"] in set(doc_ids)]
    texts = {d["doc_id"]: storage.chunk_texts(d["doc_id"]) for d in docs}
    if sum(len(c) for t in texts.values() for c in t) <= _context_budget(think, reserve):
        return []                                   # fits: the whole text goes in as it is
    # Spreadsheets aren't read part by part: their computed figures already cover every row
    # (see _context_for), and notes on batches of rows would lose the exact numbers.
    docs = [d for d in docs if not _is_sheet(d["filename"])]
    size, parts = _part_chars(), []
    for d in docs:
        buf, used = [], 0
        def flush():
            if not buf:
                return
            pages = [int(p) for c in buf for p in _PAGE.findall(c.split("\n", 1)[0])]
            where = (f"pages {min(pages)}–{max(pages)}" if min(pages) != max(pages) else f"page {pages[0]}") if pages \
                else f"part {sum(1 for p in parts if p['doc_id'] == d['doc_id']) + 1}"
            parts.append({"doc_id": d["doc_id"], "filename": d["filename"], "label": f"{d['filename']}, {where}",
                          "where": where, "text": "\n\n".join(buf)})
        for c in texts[d["doc_id"]]:
            if buf and used + len(c) > size:
                flush(); buf, used = [], 0
            buf.append(c); used += len(c) + 2
        flush()
    return parts


def _notes_for(part) -> str:
    import hashlib as _h
    s = ai.load_settings()
    model = s.get("ollama_chat_model") if s.get("provider") == "ollama" else ai.NVIDIA_CHAT_MODEL
    key = f"{part['doc_id']}:" + _h.sha1(f"{NOTES_VERSION}|{model}|{part['text']}".encode()).hexdigest()
    cached = storage.get_notes(key)
    if cached:
        return cached
    out = ai.chat(NOTES_PROMPT, f"Document: {part['filename']} ({part['where']})\n\n{part['text']}")
    hider = getattr(out, "redactor", None)
    notes = hider.restore(out, "full", html_escape=False) if hider and hider.count else str(out)
    notes = ai._THINK.sub("", notes).strip()
    if notes:
        storage.put_notes(key, notes)              # stored on this computer only, removed with the document
    return notes


def _read_whole(parts, budget: int):
    """Reads every part (notes per part, combined if they're still too long). Yields
    ("progress", label) while working and finally ("context", text)."""
    shown = parts[:MAX_PARTS]
    notes = [None] * len(shown)
    online = ai.load_settings().get("provider") == "nvidia"
    if online:                                      # NVIDIA: three parts at a time
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(_notes_for, p): i for i, p in enumerate(shown)}
            done = 0
            for f in as_completed(futures):
                notes[futures[f]] = f.result(); done += 1
                yield "progress", {"label": f"Reading the whole document: part {done} of {len(shown)}", "done": done, "total": len(shown)}
    else:
        for i, p in enumerate(shown):
            yield "progress", {"label": f"Reading the whole document: part {i + 1} of {len(shown)} ({p['where']})", "done": i, "total": len(shown)}
            notes[i] = _notes_for(p)
    blocks = [f"[Source: {p['filename']} | {p['where']} | notes]\n{n}" for p, n in zip(shown, notes) if n]
    step = 1
    while sum(len(b) for b in blocks) > budget and len(blocks) > 1:     # very long documents: merge notes
        yield "progress", {"label": f"Combining the notes (step {step})", "done": 0, "total": 0}
        groups, cur = [], []
        for b in blocks:
            if cur and sum(len(x) for x in cur) + len(b) > _part_chars():
                groups.append(cur); cur = []
            cur.append(b)
        if cur:
            groups.append(cur)
        merged = []
        for g in groups:
            out = ai.chat(COMBINE_PROMPT, "\n\n".join(g))
            first = g[0].split("\n", 1)[0].replace(" | notes]", "").replace("[Source: ", "")
            last = g[-1].split("\n", 1)[0].split(" | ")[1] if " | " in g[-1].split("\n", 1)[0] else ""
            merged.append(f"[Source: {first}{(' to ' + last) if len(g) > 1 else ''} | notes]\n{ai._THINK.sub('', str(out)).strip()}")
        blocks, step = merged, step + 1
    intro = ("These are notes on every part of the document(s), in order, so together they cover the whole text"
             + (f" (the first {len(shown)} of {len(parts)} parts)" if len(parts) > len(shown) else "") + ".")
    yield "context", intro + "\n\n" + "\n\n".join(blocks)


def _for_documents(question: str) -> str:
    """The question, framed for the document instructions (an explicit nudge helps small models)."""
    return question + "\n\n(Answer from the document excerpts above.)"


def _photo_prompt(photos, user_prompt: str) -> str:
    names = "\n".join(f"{i + 1}. {name}" for i, (name, _) in enumerate(photos))
    return (f"The images attached to this message are these files, in this order:\n{names}\n"
            "Look at the images to answer. Excerpts marked 'image description' are earlier notes "
            "about photos; trust what you see in the attached images over those notes. "
            "Say which file each part of your answer comes from.\n" + PHOTO_ANSWER_GUIDE + "\n\n" + user_prompt)


# Simple factual questions get short answers, whatever model wrote them: no tables, charts,
# headings, Key findings or Note unless the question asks for them.
_ASKS_STRUCTURE = re.compile(
    r"\b(chart|graph|plot|visuali[sz]\w*|diagram|draw|table|tabular|key\s+(findings|points|takeaways)|summar\w*|overview"
    r"|analy[sz]\w*|review\w*|assess\w*|evaluat\w*|compar\w*|contrast|versus|vs|explain\w*|describe|discuss|detail\w*"
    r"|list\w*|break\s*down|breakdown|step\s+by\s+step|trend\w*|each|every|all\s+(the|of)|why|how\s+(does|do|did|can|could|would|should)"
    r"|report|conclusion|findings|insights?|recommend\w*|pros|cons|risks?|plan)\b", re.I)


def _is_simple(question: str) -> bool:
    q = (question or "").strip()
    return bool(q) and len(q.split()) <= 25 and not _ASKS_STRUCTURE.search(q)


SHORT_ANSWER = ("\n(This is a simple factual question: answer in 1 to 3 sentences with the exact figures. "
                "No headings, tables, charts, Key findings or Note.)")
_SUMMARY_HEAD = re.compile(r"<h[34]>\s*(key\s+(findings|takeaways|points)|summary|conclusions?|in\s+short)\s*:?\s*</h[34]>", re.I)


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}", re.sub(r"<[^>]+>", " ", text.lower()))}


def _numbers(text: str) -> set:
    return {x.replace(",", "").rstrip(".") for x in re.findall(r"(?<![A-Za-z\d])\d[\d,]*(?:\.\d+)?", re.sub(r"<[^>]+>", " ", text))}   # not "Q3", "FY2027"


def _repeats(point: str, earlier: str) -> bool:
    """A finding that says what an earlier sentence already said: same figures, mostly same words."""
    pw, ew = _words(point), _words(earlier)
    if not pw or not ew:
        return False
    nums = _numbers(point)
    overlap = len(pw & ew) / min(len(pw), len(ew))
    if nums:
        return nums <= _numbers(earlier) and overlap >= 0.35
    return len(pw & ew) / len(pw | ew) >= 0.6


def _drop_repeated_findings(answer: str) -> str:
    """Key findings / Summary points that only repeat an earlier point are left out."""
    m = _SUMMARY_HEAD.search(answer)
    if not m:
        return answer
    before, after = answer[:m.start()], answer[m.end():]
    nxt = re.search(r"<h[34]>|^<b>Note:</b>|^Note:", after, re.M)
    section, rest = (after[:nxt.start()], after[nxt.start():]) if nxt else (after, "")
    prose = re.sub(r"<table\b.*?</table>", " ", before, flags=re.S | re.I)      # tables aren't "said" yet
    earlier = [x for x in re.split(r"\n|(?<=[.!?])\s+(?=\d+\.\s)", prose) if len(_words(x)) >= 3]
    points = re.split(r"(?m)^(?=\s*\d{1,2}\.\s)", section)
    kept = [pt for pt in points if not re.match(r"\s*\d{1,2}\.\s", pt) or not any(_repeats(pt, e) for e in earlier)]
    numbered = [k for k in kept if re.match(r"\s*\d{1,2}\.\s", k)]
    if not numbered:
        return (before.rstrip() + "\n\n" + rest.lstrip()).strip()
    n = iter(range(1, 100))
    body = "".join(re.sub(r"^(\s*)\d{1,2}\.", lambda mm: f"{mm.group(1)}{next(n)}.", k) if re.match(r"\s*\d{1,2}\.\s", k) else k for k in kept)
    if not body.endswith("\n") and rest:
        body += "\n"
    return before + m.group(0) + body + rest


def _shorten(answer: str) -> str:
    """For a simple factual question: keep the plain answer, without the analysis layout."""
    text = re.sub(r"\n?\[chart:[^\]\n]*\]\n?", "\n", answer)
    m = _SUMMARY_HEAD.search(text)
    if m:
        after = text[m.end():]
        nxt = re.search(r"<h[34]>", after)
        trimmed = text[:m.start()] + (after[nxt.start():] if nxt else "")
        if _plain_len(trimmed) >= 40:
            text = trimmed
    no_note = re.sub(r"(?m)^\s*(<b>)?Note:(</b>)?.*$", "", text)
    if _plain_len(no_note) >= 40:
        text = no_note
    no_tables = re.sub(r"<table\b.*?</table>", "", text, flags=re.S | re.I)
    if _plain_len(no_tables) >= 60:
        text = no_tables
    no_heads = re.sub(r"<h[34]>.*?</h[34]>", "", text, flags=re.S | re.I)
    if _plain_len(no_heads) >= 40:
        text = no_heads
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _plain_len(html_text: str) -> int:
    return len(re.sub(r"\s+", " ", re.sub(r"<[^>]+>|\[chart:[^\]]*\]", " ", html_text)).strip())


def _shape(final: str, question: str = None) -> str:
    """Layout rules that hold for every model: no repeated findings; simple questions stay short."""
    if not question:
        return final
    final = _drop_repeated_findings(final)
    return _shorten(final) if _is_simple(question) else _add_chart(final, question)


def _finish(raw: str, hider, question: str = None) -> str:
    """The answer as shown: cleaned up, with hidden secrets restored (masked or real, per Settings)."""
    final = _shape(clean_llm_response(raw), question)
    if hider and hider.count:
        final = hider.restore(final, appdata.load_settings()["secrets_in_answers"], html_escape=True)
    return final


_OPEN_THINK = re.compile(r"<think>.*$", re.S)
_HALF_TAG = re.compile(r"<[^>]*$")
_HALF_PLACEHOLDER = re.compile(r"\[[A-Z_]*\d*$")


def _partial(raw: str, hider, question: str = None) -> str:
    """An answer still being written, ready to show: finished parts cleaned like the final answer,
    and nothing half-written that would flash (an open <think> block, a cut-off tag or placeholder)."""
    text = ai._THINK.sub("", raw)
    text = _OPEN_THINK.sub("", text)
    text = _HALF_TAG.sub("", text)
    # a table still being written shows once it's complete (half a table would jump around)
    if text.lower().rfind("<table") > text.lower().rfind("</table>"):
        text = text[:text.lower().rfind("<table")]
    text = re.sub(r"(\n[ \t]*\|[^\n]*)+\s*$", "\n", text)
    text = re.sub(r"\[\s*c[^\]\n]*$", "", text, flags=re.I)
    if hider and hider.count:
        text = _HALF_PLACEHOLDER.sub("", text)
    return _finish(text, hider, question) if text.strip() else ""


@app.post("/query/stream")
async def query_stream(
    session_id: str = Form(None),
    question: str = Form(...),
    doc_ids: List[str] = Form([]),
    chat_id: str = Form(None),
    chat_title: str = Form(None),
):
    """Like /query, but the answer streams as it is written (like ChatGPT): one JSON object per line,
    {"type": "partial", "answer": "<the answer so far>"} several times a second, then
    {"type": "done", "answer": "<final answer>"} or {"type": "error", "detail": "..."}."""
    context, photos, parts = "", [], []
    retrieval_error = None
    # Conversation memory: a follow-up becomes a complete question for searching; recent exchanges go along.
    pairs = await run_in_threadpool(_history, session_id, chat_id)
    history = _history_block(pairs)
    searched = await run_in_threadpool(_standalone, question, pairs) if doc_ids else question
    think = ai.should_think(searched) and bool(doc_ids) and not _ABOUT_DOCUMIND.search(question or "")
    if session_id and doc_ids:
        try:
            parts = await run_in_threadpool(_whole_document_parts, session_id, searched, doc_ids, think, len(history))
            if not parts:
                context, photos = await run_in_threadpool(_retrieve, session_id, searched, doc_ids, think, len(history))
        except ai.AIError as e:
            retrieval_error = str(e)
        except Exception as e:
            print(f"Search error: {e}")
    system_prompt, note = _instructions(session_id, question, doc_ids, context or ("notes" if parts else ""))
    if system_prompt is HELP_SYSTEM_PROMPT:
        context, photos, parts = "", [], []          # a question about DocuMind itself: no excerpts needed
    think = think and bool(context or parts)
    asked = question if searched == question else f"{question}\n(In full: {searched})"
    asked = _for_documents(asked) if ((context or parts) and system_prompt is ANSWER_SYSTEM_PROMPT) else asked
    if system_prompt is ANSWER_SYSTEM_PROMPT and _is_simple(question):
        asked += SHORT_ANSWER
    with_history = lambda ctx: (history + "\n\n" if history else "") + _user_prompt(ctx, asked, note)
    user_prompt = with_history(context)

    def events():
        line = lambda obj: json.dumps(obj) + "\n"
        if retrieval_error:
            yield line({"type": "error", "detail": retrieval_error})
            return
        nonlocal_prompt = user_prompt
        try:
            if parts:
                # Whole-document analysis: notes on every part first, then the answer from them.
                for kind, value in _read_whole(parts, _context_budget(think, len(history))):
                    if kind == "progress":
                        yield line({"type": "progress", **value})
                    else:
                        nonlocal_prompt = with_history(value)
                yield line({"type": "progress", "label": "Writing the answer", "done": len(parts), "total": len(parts), "read": min(len(parts), MAX_PARTS)})
            if photos:
                # Questions about photos: the image model looks at them again (answered in one go).
                if think:
                    yield line({"type": "thinking"})
                raw = ai.answer_with_images(system_prompt, _photo_prompt(photos, user_prompt), photos, think=think)
                final = _finish(raw, getattr(raw, "redactor", None), question)
            else:
                pieces, hider = ai.chat_stream(system_prompt, nonlocal_prompt, think=think)
                raw, sent, last = "", "", 0.0
                thinking_shown = False
                for piece in pieces:
                    # Reasoning (separate pieces, or an open <think> block): show "Thinking...", never the text.
                    if isinstance(piece, ai.Thought) or (not sent and _OPEN_THINK.search(raw + piece) and not ai._THINK.sub("", raw + piece).strip()):
                        if not isinstance(piece, ai.Thought):
                            raw += piece
                        if not thinking_shown:
                            yield line({"type": "thinking"})
                            thinking_shown = True
                        continue
                    raw += piece
                    now = time.monotonic()
                    if now - last >= 0.05:          # at most ~20 updates a second
                        shown = _partial(raw, hider, question)
                        if shown and shown != sent:
                            yield line({"type": "partial", "answer": shown})
                            sent, last = shown, now
                raw = ai._THINK.sub("", raw).strip()
                if not raw:
                    raise ai.AIError("The AI returned an empty answer. Try asking again.")
                final = _finish(raw, hider, question)
        except ai.AIError as e:
            yield line({"type": "error", "detail": str(e)})
            return
        except Exception as e:
            yield line({"type": "error", "detail": f"LLM failed: {e}"})
            return
        if session_id:
            storage.add_messages(session_id, [("user", question), ("assistant", final)], chat_id, chat_title)
        yield line({"type": "done", "answer": final})

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache"})


@app.post("/query")
async def query(
    session_id: str = Form(None),
    question: str = Form(...),
    doc_ids: List[str] = Form([]),
    chat_id: str = Form(None),
    chat_title: str = Form(None),
):
    context = ""
    photos = []  # (filename, jpeg) the image model should look at again
    
    pairs = await run_in_threadpool(_history, session_id, chat_id)
    history = _history_block(pairs)
    searched = await run_in_threadpool(_standalone, question, pairs) if doc_ids else question
    think = ai.should_think(searched) and bool(doc_ids) and not _ABOUT_DOCUMIND.search(question or "")
    if session_id and doc_ids and len(doc_ids) > 0:
        try:
            parts = await run_in_threadpool(_whole_document_parts, session_id, searched, doc_ids, think, len(history))
            if parts:
                def read_all():
                    return next(v for k, v in _read_whole(parts, _context_budget(think, len(history))) if k == "context")
                context = await run_in_threadpool(read_all)
            else:
                context, photos = await run_in_threadpool(_retrieve, session_id, searched, doc_ids, think, len(history))
        except ai.AIError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            print(f"Search error: {e}")

    system_prompt, note = _instructions(session_id, question, doc_ids, context)
    if system_prompt is HELP_SYSTEM_PROMPT:
        context, photos = "", []          # a question about DocuMind itself: no excerpts needed
    asked = question if searched == question else f"{question}\n(In full: {searched})"
    asked = _for_documents(asked) if (context and system_prompt is ANSWER_SYSTEM_PROMPT) else asked
    if system_prompt is ANSWER_SYSTEM_PROMPT and _is_simple(question):
        asked += SHORT_ANSWER
    user_prompt = (history + "\n\n" if history else "") + _user_prompt(context, asked, note)

    try:
        if photos:
            # The question is about photos: the image model looks at them again and answers,
            # instead of the chat model (one model in memory at a time).
            names = "\n".join(f"{i + 1}. {name}" for i, (name, _) in enumerate(photos))
            photo_prompt = (f"The images attached to this message are these files, in this order:\n{names}\n"
                            "Look at the images to answer. Excerpts marked 'image description' are earlier notes "
                            "about photos; trust what you see in the attached images over those notes. "
                            "Say which file each part of your answer comes from.\n" + PHOTO_ANSWER_GUIDE + "\n\n" + user_prompt)
            raw_answer = await run_in_threadpool(ai.answer_with_images, system_prompt, photo_prompt, photos, None, think and bool(context))
        else:
            raw_answer = await run_in_threadpool(ai.chat, system_prompt, user_prompt, None, think and bool(context))
        final_answer = _shape(clean_llm_response(raw_answer), question)
        hider = getattr(raw_answer, "redactor", None)
        if hider and hider.count:
            # Online AI answered with placeholders; show masked (default) or real values.
            final_answer = hider.restore(final_answer, appdata.load_settings()["secrets_in_answers"], html_escape=True)
    except ai.AIError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM failed: {str(e)}")

    if session_id:
        storage.add_messages(session_id, [("user", question), ("assistant", final_answer)], chat_id, chat_title)
    return {"answer": final_answer}


# How to answer questions about photos, especially product photos ("What is this? What is it for?").
PHOTO_ANSWER_GUIDE = """When the question is about what something in a photo is, or what it is for:
1. Say what it is as specifically as the photo allows (for example "a cordless drill with a battery pack", not just "a tool"). If you are not sure, say what it looks like and the most likely options.
2. Describe the visible features that matter: parts, controls, ports, materials, colour, size cues and condition.
3. Explain what it is typically used for and how, from general knowledge, and say that this is general knowledge rather than something shown in the photo.
4. Name a brand, model or text only if it is visible in the photo, and copy it exactly. Do not guess prices, specifications or model numbers.
5. If the photo is unclear (blurry, partly hidden, only packaging), say so and what would help (another angle, the label)."""

MAX_PHOTOS_PER_QUESTION = 1 if appdata.LOW_MEMORY else 3   # each photo is ~800 tokens of the image model's window
PHOTO_EXCERPTS = 5 if appdata.LOW_MEMORY else 8             # text excerpts sent along with photos
PHOTO_SCORE_MARGIN = 0.05         # photos scoring this close to the best match are looked at too


def _photos_to_look_at(results) -> list:
    """When the best match for a question is a photo description, return the matching photos
    (best first, at most 3) so the image model can look at them again. Otherwise none."""
    if not results or not ai.vision_model():
        return []
    online = ai.load_settings()["provider"] == "nvidia"  # memory limits only apply to local models
    is_photo = lambda r: "| image description]" in r["content"].split("\n", 1)[0] and r.get("sha256")
    if not is_photo(results[0]):
        return []
    best, photos, seen = results[0]["similarity"], [], set()
    for r in results:
        if not is_photo(r) or r["similarity"] < best - PHOTO_SCORE_MARGIN or r["sha256"] in seen:
            continue
        data = storage.load_image(r["sha256"])
        if data:
            name = r["content"].split("\n", 1)[0][len("[Source: "):].split(" | ")[0]
            photos.append((name, data))
            seen.add(r["sha256"])
        if len(photos) == (3 if online else MAX_PHOTOS_PER_QUESTION):
            break
    return photos


def _retrieve(session_id: str, question: str, doc_ids: list[str], think: bool = False, reserve: int = 0):
    """Returns (context text, photos for the image model)."""
    model = ai.embed_model_id()
    # Documents indexed with another provider's model (the user switched AI in Settings):
    # re-embed their stored chunks with the current model first, so vectors are comparable.
    for doc in storage.documents_with_other_model(doc_ids, model):
        texts = storage.chunk_texts(doc["doc_id"])
        if texts:
            print(f"Re-embedding {doc['filename']} for {model}")
            storage.replace_embeddings(doc["doc_id"], model, ai.embed(texts, kind="passage"))
    q_emb = ai.embed([question], kind="query")[0]
    results = storage.search_chunks(session_id, q_emb, doc_ids, model, top_k=15, question=question)   # meaning + keywords
    photos = _photos_to_look_at(results)
    online = ai.load_settings()["provider"] == "nvidia"
    if photos:
        # The image model's window is smaller than the chat model's: keep its excerpts short.
        used = results[:8 if online else PHOTO_EXCERPTS]
        return "\n\n".join(r["content"] for r in used), photos
    return _context_for(session_id, question, doc_ids, results, think, reserve), photos


_BROAD = re.compile(r"summar|overview|analy[sz]|review|explain|describe|key\s+points|main\s+points|tl;?dr|gist"
                    r"|what('s|\s+is)\s+(this|the|it)\b.*\babout|about\s+(this|the)\s+(doc|file|pdf|report|paper)"
                    r"|(this|the)\s+(document|file|pdf|report|paper)\b", re.I)


_COMPUTED = "computed by DocuMind"
_SHEET_EXT = (".xlsx", ".csv", ".tsv")


def _is_sheet(filename: str) -> bool:
    return (filename or "").lower().endswith(_SHEET_EXT)


def _context_budget(think: bool = False, reserve: int = 0) -> int:
    """How much document text (characters) fits beside the instructions, the answer and, when the
    model thinks first, its reasoning (they all share the context window)."""
    try:
        s = ai.load_settings()
        if s.get("provider") == "nvidia":
            return 60000
        tokens = ai.effective_context(s)
    except Exception:
        tokens = 16384
    room = 2048 + 1500 + (ai.think_room(s) if think else 0)
    return max(4000, (tokens - room) * 3 - reserve)      # ~3 characters per token; reserve: the conversation


def _context_for(session_id, question: str, doc_ids, results, think: bool = False, reserve: int = 0) -> str:
    """The excerpts the AI reads. Small documents: all of them, in order, so "analyze this" sees the
    whole document. Larger ones: the best matches; for broad questions, plus each document's opening."""
    budget = _context_budget(think, reserve)
    newest_first = [d["doc_id"] for d in reversed(storage.list_documents(session_id)) if d["doc_id"] in set(doc_ids)]
    whole = {d: storage.chunk_texts(d) for d in newest_first}
    if sum(len(c) for texts in whole.values() for c in texts) <= budget:
        return "\n\n".join(c for d in newest_first for c in whole[d])
    picked, used = [], 0

    def add(text):
        nonlocal used
        if text in picked or used + len(text) > budget:
            return False
        picked.append(text)
        used += len(text) + 2
        return True

    # Spreadsheets: the figures DocuMind computed from every row come first, so totals,
    # comparisons and per-category tables are exact even when the rows don't all fit.
    for d in newest_first:
        for c in whole[d]:
            if _COMPUTED in c.split("\n", 1)[0]:
                add(c)
    if _BROAD.search(question or ""):
        share = budget // 3 // max(1, len(newest_first))
        for d in newest_first:
            taken = 0
            for c in whole[d]:
                if c in picked:
                    continue
                if taken + len(c) > share or not add(c):
                    break
                taken += len(c)
    for r in results:
        add(r["content"])
    return "\n\n".join(picked)

@app.delete("/session/{session_id}")
def delete_session_route(session_id: str):
    storage.clear_session(session_id)
    return {"status": "cleared"}

class RenameIn(BaseModel):
    name: str


def _clean_name(name: str, limit: int) -> str:
    name = " ".join((name or "").split())
    if not name:
        raise HTTPException(status_code=400, detail="The name can't be empty.")
    if any(ch in name for ch in '/\\'):
        raise HTTPException(status_code=400, detail="The name can't contain / or \\.")
    return name[:limit]


class PinIn(BaseModel):
    pinned: bool


@app.put("/session/{session_id}/chat/{chat_id}/pin")
def pin_chat_route(session_id: str, chat_id: str, body: PinIn):
    storage.pin_chat(session_id, chat_id, body.pinned)
    return {"pinned": body.pinned}


@app.patch("/session/{session_id}/chat/{chat_id}")
def rename_chat_route(session_id: str, chat_id: str, body: RenameIn):
    title = _clean_name(body.name, 80)
    storage.rename_chat(session_id, chat_id, title)
    return {"title": title}


@app.patch("/session/{session_id}/document/{doc_id}")
def rename_document_route(session_id: str, doc_id: str, body: RenameIn):
    name = _clean_name(body.name, 200)
    if not storage.rename_document(session_id, doc_id, name):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"filename": name}


_SOURCE_LINE = re.compile(r"^\[Source: [^\]|]*(?:\|\s*([^\]]*))?\]\s*")


@app.get("/session/{session_id}/document/{doc_id}/chunks")
def document_chunks_route(session_id: str, doc_id: str):
    """Every excerpt of a document as stored for search, with where it came from (page, slide, sheet...)."""
    doc = storage.get_document(session_id, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    out = []
    for idx, content in storage.document_chunks(session_id, doc_id):
        m = _SOURCE_LINE.match(content)
        out.append({"index": idx, "where": (m.group(1) or "").strip() if m else "",
                    "text": content[m.end():] if m else content})
    return {"filename": doc["filename"], "chunks": out}


def _original(session_id: str, doc_id: str):
    doc = storage.get_document(session_id, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    data = storage.load_original(doc_id)
    if data is None:
        raise HTTPException(status_code=410, detail="This file was indexed before DocuMind kept copies for viewing. "
                                                    "Upload it again to view it here.")
    return doc, data


@app.get("/session/{session_id}/document/{doc_id}/view")
def view_document(session_id: str, doc_id: str):
    from . import viewer
    doc, data = _original(session_id, doc_id)
    try:
        info = viewer.describe(data, doc["filename"])
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"This file can't be shown: {e}")
    return {"filename": doc["filename"], **info}


@app.get("/session/{session_id}/document/{doc_id}/page/{index}")
def view_page(session_id: str, doc_id: str, index: int, scale: float = 2.0):
    from . import viewer
    doc, data = _original(session_id, doc_id)
    try:
        png = viewer.page_image(data, index, scale)
    except IndexError:
        raise HTTPException(status_code=404, detail="No such page.")
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


_IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
                ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff"}


@app.get("/session/{session_id}/document/{doc_id}/file")
def view_file(session_id: str, doc_id: str):
    doc, data = _original(session_id, doc_id)
    ext = os.path.splitext(doc["filename"].lower())[1]
    if ext in (".tif", ".tiff", ".bmp"):          # webviews can't show these: convert to PNG
        from PIL import Image
        import io as _io
        buf = _io.BytesIO()
        Image.open(_io.BytesIO(data)).save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
    return Response(content=data, media_type=_IMAGE_TYPES.get(ext, "application/octet-stream"))


@app.get("/ai/ready")
def ai_ready():
    """Whether the AI can answer right now. Offline: Ollama is running and an LLM, a model that reads
    images and an embedding model are loaded. Online: an NVIDIA key is saved."""
    settings = appdata.load_settings()
    if settings.get("provider") == "nvidia":
        key = bool(appdata.public_settings().get("nvidia_key_set"))
        return {"ready": key, "missing": [] if key else ["an NVIDIA API key (save it first)"]}
    url = settings.get("ollama_url") or "http://localhost:11434"
    if not ollama_setup.version(url):
        return {"ready": False, "missing": ["Ollama installed and started"]}
    try:
        in_memory = [m["model"] for m in ollama_setup.loaded(url)]
    except Exception:
        in_memory = []
    have = {"llm": False, "vision": False, "embedding": False}
    for model in in_memory:
        for job in ollama_setup.jobs_of(url, model):
            have[job] = True
    labels = {"llm": "an LLM", "vision": "a vision model", "embedding": "an embedding model"}
    missing = [f"{labels[k]} loaded" for k, ok in have.items() if not ok]
    return {"ready": not missing, "missing": missing}


@app.delete("/session/{session_id}/chat/{chat_id}")
def delete_chat_route(session_id: str, chat_id: str):
    storage.delete_chat(session_id, chat_id)
    return {"status": "deleted"}


SUGGEST_PROMPT = """Write exactly 3 short questions a person would ask about the document excerpt below.
Rules:
1. Write every question in English.
2. Each question has at most 7 words and ends with a question mark.
3. Ask about the document's real content (names, numbers, topics), not about the file itself.
4. Reply with the 3 questions only, one per line, with no numbering and nothing else."""

# Used when the AI can't be reached or its questions aren't usable.
GENERIC_QUESTIONS = ["What is this document about?", "What are the key points?", "What should I check first?"]

# Every English question has at least one of these words; questions in other languages
# (like "¿Cuántos proveedores diferentes hay?") are thrown out.
_ENGLISH_WORDS = {
    "what", "how", "who", "whom", "whose", "which", "when", "where", "why", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "should", "will", "would", "has", "have", "had", "the", "of",
    "in", "for", "to", "and", "this", "these", "that", "many", "much", "list", "any", "there",
}


def _is_english(question: str) -> bool:
    if any(ch in question for ch in "¿¡"):
        return False
    letters = [ch for ch in question if ch.isalpha()]
    if not letters or sum(ch.isascii() for ch in letters) / len(letters) < 0.9:
        return False
    words = re.findall(r"[a-z']+", question.lower())
    return any(w in _ENGLISH_WORDS for w in words)


# Common words of English and of other languages written in Latin letters (words they share with
# English are left out). A document is English if English words outnumber any other language's.
_EN_COMMON = _ENGLISH_WORDS | {
    "a", "an", "it", "its", "be", "been", "with", "on", "at", "by", "from", "as", "or", "not", "but",
    "they", "their", "we", "our", "you", "your", "he", "she", "his", "her", "if", "then", "than", "all",
    "also", "about", "into", "more", "other", "such", "only", "may", "must", "each", "per", "total",
    "date", "name", "amount", "number", "page", "report", "price", "year", "new", "use", "used",
}
_OTHER_COMMON = {
    "es": {"el", "la", "los", "las", "del", "que", "y", "en", "por", "para", "con", "una", "uno", "es", "se",
           "su", "sus", "al", "lo", "como", "más", "pero", "sus", "este", "esta", "son", "fecha", "total", "nombre"},
    "fr": {"le", "la", "les", "des", "du", "et", "est", "une", "un", "pour", "dans", "que", "qui", "sur", "pas",
           "avec", "au", "aux", "ce", "cette", "sont", "par", "plus", "nous", "vous", "date", "nom"},
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "auf", "für", "von", "zu", "den",
           "dem", "des", "sich", "auch", "wird", "sind", "oder", "bei", "nach", "datum", "betrag"},
    "pt": {"o", "os", "as", "da", "do", "das", "dos", "e", "em", "um", "uma", "para", "com", "não", "que",
           "por", "mais", "como", "ao", "foi", "são", "data", "nome", "valor"},
    "it": {"il", "lo", "gli", "della", "del", "dei", "delle", "e", "che", "di", "un", "una", "per", "con",
           "non", "sono", "anche", "come", "alla", "nel", "data", "nome", "importo"},
    "nl": {"de", "het", "een", "en", "van", "is", "dat", "niet", "met", "voor", "op", "zijn", "ook", "aan",
           "naar", "bij", "worden", "datum", "bedrag"},
}


def _document_is_english(text: str) -> bool:
    """Most letters Latin, and more common English words than common words of another language."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters or sum(ch.isascii() for ch in letters) / len(letters) < 0.85:
        return False                    # Hindi, Chinese, Arabic, Russian... or accent-heavy text
    words = re.findall(r"[^\W\d_]+", text.lower())
    english = sum(w in _EN_COMMON for w in words)
    other = max(sum(w in common for w in words) for common in _OTHER_COMMON.values())
    return other < 3 or english >= other


_STOP = _EN_COMMON | {"document", "file", "key", "main", "points", "list", "give", "tell", "show", "describe",
                      "summarize", "summary", "explain", "mentioned", "listed", "included", "between", "most"}


def _about_document(question: str, text: str) -> bool:
    """The question names at least one thing in the document (a word, or its stem)."""
    body = text.lower()
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9'-]+", question.lower()) if w not in _STOP and len(w) >= 3]
    if not words:
        return False
    return any(w in body or (len(w) >= 6 and w[:5] in body) for w in words)


def _parse_questions(text: str) -> list[str]:
    out = []
    for line in re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).splitlines():
        q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').replace("**", "").strip()
        if q.endswith("?") and 3 <= len(q) <= 80 and _is_english(q) and q not in out:
            out.append(q)
    return out[:3]


@app.post("/suggest")
async def suggest_questions(session_id: str = Form(...), doc_id: str = Form(...)):
    """Three short English questions about one document, for the 'Try asking' row.
    A document with (almost) no text gets none, and the row is hidden."""
    # Excerpts start with a "[Source: file | location]" line for answers; it is not content.
    chunks = [re.sub(r"^\[Source: [^\]]*\]\s*", "", c) for c in storage.first_chunks(session_id, doc_id)]
    excerpt = "\n\n".join(chunks)[:3000]
    if sum(ch.isalpha() for ch in excerpt) < 40:
        return {"questions": [], "reason": "empty"}
    if not _document_is_english(excerpt):
        return {"questions": [], "reason": "not_english"}
    questions = []
    for _ in range(2):    # one retry if the first reply had no usable English questions
        try:
            raw = await run_in_threadpool(ai.chat, SUGGEST_PROMPT, f"Document excerpt:\n{excerpt}")
        except Exception:
            break
        text = str(raw)
        hider = getattr(raw, "redactor", None)
        if hider and hider.count:
            text = hider.restore(text, "masked", html_escape=False)
        for q in _parse_questions(text):            # only questions about this document
            if q not in questions and _about_document(q, excerpt):
                questions.append(q)
        questions = questions[:3]
        if len(questions) == 3:
            break
    if len(questions) < 3:
        questions = (questions + [q for q in GENERIC_QUESTIONS if q not in questions])[:3]
    return {"questions": questions}


@app.delete("/session/{session_id}/document/{doc_id}")
def delete_document_route(session_id: str, doc_id: str):
    storage.delete_document(session_id, doc_id)
    return {"status": "deleted"}