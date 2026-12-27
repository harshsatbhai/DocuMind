"""The embedding model gets ready by itself: DocuMind downloads it (if needed) and loads it in the
background as soon as Ollama runs, with no click. The LLM and vision model stay the user's choice:
they download with "Download models" and load with Load."""
import threading
import time

import httpx

from . import appdata, ollama_setup

_lock = threading.Lock()
_thread = None
_state = {"model": None, "status": "idle", "completed": 0, "total": 0, "error": None}

WAIT_FOR_OLLAMA = 15 * 60      # seconds to wait for Ollama to be installed and started


def status() -> dict:
    with _lock:
        return dict(_state)


def _set(**kw):
    with _lock:
        _state.update(kw)


def ensure(url: str = None):
    """Start getting the chosen embedding model ready in the background (once at a time)."""
    global _thread
    s = appdata.load_settings()
    if s.get("provider") != "ollama":
        return
    url = url or s.get("ollama_url") or "http://localhost:11434"
    with _lock:
        if _thread and _thread.is_alive():
            return
        _thread = threading.Thread(target=_run, args=(url,), daemon=True)
        _thread.start()


def _wanted() -> str:
    return (appdata.load_settings().get("ollama_embed_model") or "").strip()


def _run(url: str):
    model = _wanted()
    if not model:
        return
    _set(model=model, status="waiting", error=None, completed=0, total=0)
    deadline = time.time() + WAIT_FOR_OLLAMA
    while not ollama_setup.version(url):
        if time.time() > deadline:
            _set(status="idle")
            return
        time.sleep(3)
    try:
        if any(ollama_setup.same_model(m["model"], model) for m in ollama_setup.loaded(url)):
            ollama_setup.choose(url, model)
            _set(status="ready")
            return
        if not any(ollama_setup.same_model(m, model) for m in ollama_setup.installed(url)):
            _set(status="downloading")
            dl = ollama_setup.Download(url, [model], ollama_setup.installed(url))
            # progress for Settings, from the download's own numbers
            t = threading.Thread(target=dl._run, daemon=True)
            t.start()
            while t.is_alive():
                item = dl.snapshot()["models"][0]
                _set(completed=item["completed"], total=item["total"])
                t.join(1)
            item = dl.snapshot()["models"][0]
            if item["status"] != "done":
                _set(status="error", error=item.get("error") or "The embedding model didn't download.")
                return
        if _wanted() != model:          # the user picked another embedding model meanwhile
            return
        _set(status="loading")
        ollama_setup.load(url, model, "embedding", 8192)
        ollama_setup.choose(url, model)    # loads by itself next time DocuMind opens
        _set(status="ready")
    except ollama_setup.NotEnoughMemory:
        _set(status="error", error=f"Not enough memory to load {model}.")
    except (RuntimeError, httpx.HTTPError, ValueError) as e:
        _set(status="error", error=str(e) or "The embedding model couldn't be loaded.")
    finally:
        # a different embedding model was chosen while this one was on its way: get that one too
        if _wanted() and _wanted() != model:
            threading.Timer(0.5, ensure, args=(url,)).start()
