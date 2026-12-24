"""Offline setup without Terminal: find Ollama, start it, and download models through it.

Models are downloaded by Ollama itself (its /api/pull), so DocuMind needs no special permission and
never runs an installer. Ollama keeps partly downloaded files, so a cancelled or interrupted
download continues where it stopped the next time.
"""
import json
import os
import platform
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import httpx

from . import models_list

SYSTEM = platform.system()  # "Darwin", "Windows" or "Linux"

# Approximate download sizes, used until Ollama reports the real ones and for the disk-space check.
APPROX_GB = {"qwen3.5:9b": 6.6, "qwen3.5:4b": 3.4, "llama3.1:8b": 4.9, "llama3.2:3b": 2.0,
             "qwen3-vl:8b": 6.1, "qwen3-vl:4b": 3.3, "nomic-embed-text": 0.3}
DEFAULT_GB = 5.0
SPARE_GB = 1.0          # keep at least this much free space after downloading
RETRIES = 3             # reconnect attempts when the connection drops mid-download


def _gb(model: str) -> float:
    entry = models_list.find(model)
    return (entry or {}).get("download_gb") or APPROX_GB.get(model, DEFAULT_GB)


def role_of(model: str) -> str:
    entry = models_list.find(model)
    if entry:
        if entry["category"] == "embedding":
            return "Embedding model"
        if entry["category"] == "vision":
            return "Vision model"
        return "LLM and vision model" if entry.get("vision") else "LLM"
    m = model.lower()
    if "embed" in m:
        return "Embedding model"
    if m.startswith("qwen3.5"):
        return "LLM and vision model"
    if "-vl" in m or "vision" in m or "llava" in m:
        return "Vision model"
    return "LLM"


# ---------------------------------------------------------------- finding and starting Ollama

def _candidates():
    home = Path.home()
    if SYSTEM == "Darwin":
        return [Path("/Applications/Ollama.app"), home / "Applications/Ollama.app",
                Path("/usr/local/bin/ollama"), Path("/opt/homebrew/bin/ollama")]
    if SYSTEM == "Windows":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData/Local")) / "Programs/Ollama"
        return [local / "ollama app.exe", local / "ollama.exe"]
    return [Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama"), home / ".local/bin/ollama"]


def find_ollama():
    """Where Ollama is installed, or None. The app is started from the desktop, so PATH may be
    short; the usual install places are checked as well."""
    for path in _candidates():
        if path.exists():
            return path
    found = shutil.which("ollama")
    return Path(found) if found else None


def version(url: str):
    """Ollama's version if it is running at url, else None."""
    try:
        r = httpx.get(f"{url.rstrip('/')}/api/version", timeout=2)
        if r.status_code == 200:
            return r.json().get("version") or "unknown"
    except (httpx.HTTPError, ValueError):
        pass
    return None


def start(url: str, wait_seconds: float = 20) -> dict:
    """Open Ollama (the app on Mac and Windows, `ollama serve` otherwise) and wait until it answers."""
    if version(url):
        return {"ok": True}
    path = find_ollama()
    if not path:
        return {"ok": False, "message": "Ollama isn't installed yet."}
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    try:
        if SYSTEM == "Darwin" and path.suffix == ".app":
            subprocess.Popen(["open", "-a", str(path)], **quiet)
        elif SYSTEM == "Windows":
            flags = 0x00000008 | 0x00000200 | 0x08000000  # detached, own process group, no window
            cmd = [str(path)] if path.name == "ollama app.exe" else [str(path), "serve"]
            subprocess.Popen(cmd, creationflags=flags, **quiet)
        else:
            # its own session, so it keeps running after DocuMind closes
            subprocess.Popen([str(path), "serve"], start_new_session=True, **quiet)
    except OSError as e:
        return {"ok": False, "message": f"Couldn't start Ollama: {e}"}
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if version(url):
            return {"ok": True}
        time.sleep(0.5)
    return {"ok": False, "message": "Ollama didn't start. Open the Ollama app yourself, then try again."}


def models_dir() -> Path:
    if os.environ.get("OLLAMA_MODELS"):
        return Path(os.environ["OLLAMA_MODELS"])
    for p in (Path.home() / ".ollama/models", Path("/usr/share/ollama/.ollama/models")):
        if p.exists():
            return p
    return Path.home()


def free_gb() -> float:
    path = models_dir()
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


# ---------------------------------------------------------------- downloading models

class Download:
    """One download session for a list of models, one after another, run in a background thread."""

    def __init__(self, url: str, models: list, already_installed=()):
        self.url = url.rstrip("/")
        # models already on the computer before this download: never recorded as DocuMind's
        self.already = {_base(m) for m in already_installed}
        self.items = [{"model": m, "role": role_of(m), "status": "waiting",
                       "total": int(_gb(m) * 1e9), "completed": 0, "error": None}
                      for m in models]
        self.cancelled = threading.Event()
        self.error = None
        self.finished = False
        self.samples = deque(maxlen=60)   # (time, bytes downloaded in this session)
        self.session_bytes = 0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    # -- progress
    def snapshot(self) -> dict:
        with self.lock:
            items = [dict(i) for i in self.items]
            speed = self._speed()
        remaining = sum(max(i["total"] - i["completed"], 0) for i in items
                        if i["status"] in ("waiting", "downloading", "verifying"))
        eta = round(remaining / speed) if speed > 0 else None
        return {"running": not self.finished, "models": items, "speed": round(speed),
                "eta_seconds": eta, "error": self.error,
                "cancelled": self.cancelled.is_set(), "finished": self.finished}

    def _speed(self) -> float:
        """Bytes per second over the last ~10 seconds (needs a few seconds of data first)."""
        now = time.time()
        recent = [(t, b) for t, b in self.samples if now - t <= 10]
        if len(recent) < 2 or recent[-1][0] - recent[0][0] < 2:
            return 0.0
        (t0, b0), (t1, b1) = recent[0], recent[-1]
        return max(b1 - b0, 0) / (t1 - t0)

    # -- work
    def _run(self):
        try:
            for item in self.items:
                if self.cancelled.is_set():
                    break
                self._pull(item)
                if item["status"] == "error":
                    self.error = item["error"]
                    break
        finally:
            with self.lock:
                for item in self.items:
                    if item["status"] in ("waiting", "downloading", "verifying"):
                        item["status"] = "cancelled" if self.cancelled.is_set() else "waiting"
            self.finished = True

    def _pull(self, item):
        layers = {}            # digest -> [total, completed]
        seen = {}              # digest -> completed when first seen in this connection
        for attempt in range(RETRIES + 1):
            if self.cancelled.is_set():
                return
            seen.clear()
            try:
                with httpx.stream("POST", f"{self.url}/api/pull", json={"model": item["model"], "stream": True},
                                  timeout=httpx.Timeout(30, read=120)) as r:
                    if r.status_code != 200:
                        r.read()
                        raise _PullError(_error_text(r))
                    for line in r.iter_lines():
                        if self.cancelled.is_set():
                            return            # leaving the stream stops Ollama's download
                        if not line.strip():
                            continue
                        msg = _json(line)
                        if msg.get("error"):
                            raise _PullError(msg["error"])
                        self._progress(item, msg, layers, seen)
                        if msg.get("status") == "success":
                            with self.lock:
                                item["status"], item["completed"] = "done", item["total"]
                            if _base(item["model"]) not in self.already:
                                models_list.record_download(_base(item["model"]))
                            return
                raise httpx.ReadError("The download stopped before it finished.")
            except _PullError as e:
                with self.lock:
                    item["status"], item["error"] = "error", _friendly(str(e), item["model"])
                return
            except httpx.HTTPError as e:
                if attempt == RETRIES:
                    with self.lock:
                        item["status"] = "error"
                        item["error"] = ("The download was interrupted (" + (str(e) or type(e).__name__) + "). "
                                         "Check your internet connection and click Download models: "
                                         "it continues where it stopped.")
                    return
                time.sleep(3)

    def _progress(self, item, msg, layers, seen):
        status = msg.get("status", "")
        digest = msg.get("digest")
        with self.lock:
            if digest and msg.get("total"):
                done = int(msg.get("completed") or 0)
                if digest in seen:
                    grown = done - layers[digest][1]
                    if grown > 0:
                        self.session_bytes += grown
                else:
                    seen[digest] = done   # bytes already on disk from an earlier try don't count as speed
                layers[digest] = [int(msg["total"]), done]
                total = sum(t for t, _ in layers.values())
                approx = int(_gb(item["model"]) * 1e9)
                # until the large weights file has been announced, the expected size is a better total
                item["total"] = total if total >= approx * 0.5 else approx
                item["completed"] = sum(c for _, c in layers.values())
                item["status"] = "downloading"
                self.samples.append((time.time(), self.session_bytes))
            elif status.startswith("verifying") or status.startswith("writing"):
                item["status"] = "verifying"
            elif status and item["status"] == "waiting":
                item["status"] = "downloading"


class _PullError(Exception):
    pass


def _json(line):
    try:
        return json.loads(line)
    except ValueError:
        return {}


def _error_text(r):
    try:
        return r.json().get("error") or r.text
    except ValueError:
        return r.text or f"HTTP {r.status_code}"


def _friendly(message: str, model: str) -> str:
    low = message.lower()
    if "not found" in low or "does not exist" in low or ("manifest" in low and "unknown" in low):
        return f"Ollama couldn't find the model {model}. Check its name in Settings."
    if "space" in low:
        return "Not enough free disk space to finish the download. Free up some space and try again."
    return (f"Ollama couldn't download {model} ({message}). Check your internet connection and click "
            "Download models again: it continues where it stopped.")


# ---------------------------------------------------------------- one download at a time

_current = None
_current_lock = threading.Lock()


def start_download(url: str, models: list) -> dict:
    global _current
    with _current_lock:
        if _current and not _current.finished:
            return _current.snapshot()
        if not version(url):
            raise RuntimeError("Ollama isn't running. Start Ollama first.")
        try:
            before = installed(url)
        except (httpx.HTTPError, ValueError):
            raise RuntimeError("Can't reach Ollama. Is it running?")
        # only models not on the computer yet need space
        need = sum(_gb(m) for m in models if not any(same_model(m, b) for b in before))
        free = free_gb()
        if free < need + SPARE_GB:
            raise RuntimeError(f"Not enough free disk space: the models need about {need:.0f} GB "
                               f"and {free:.1f} GB is free. Free up some space and try again.")
        _current = Download(url, models, before)
        _current.thread.start()
        return _current.snapshot()


def cancel_download():
    if _current and not _current.finished:
        _current.cancelled.set()


def download_status():
    return _current.snapshot() if _current else None


# ---------------------------------------------------------------- models in Ollama and in memory

def _base(name: str) -> str:
    return name[:-len(":latest")] if name.endswith(":latest") else name


def same_model(a: str, b: str) -> bool:
    return _base(a) == _base(b)


def installed(url: str) -> list:
    """Names of the models downloaded in Ollama (":latest" dropped)."""
    r = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=5)
    r.raise_for_status()
    return [_base(m.get("name") or m.get("model")) for m in r.json().get("models", [])]


def loaded(url: str) -> list:
    """Models in memory right now: name, memory in bytes, and when Ollama frees them."""
    r = httpx.get(f"{url.rstrip('/')}/api/ps", timeout=5)
    r.raise_for_status()
    return [{"model": _base(m.get("name") or m.get("model")), "size": m.get("size_vram") or m.get("size") or 0,
             "expires_at": m.get("expires_at")} for m in r.json().get("models", [])]


def capabilities(url: str, model: str) -> list:
    """What a model can do, from Ollama: e.g. ["completion", "vision"] or ["embedding"]."""
    try:
        r = httpx.post(f"{url.rstrip('/')}/api/show", json={"model": model}, timeout=10)
        if r.status_code == 200:
            return list(r.json().get("capabilities") or [])
    except (httpx.HTTPError, ValueError):
        pass
    return []


LOAD_KEEP_ALIVE = -1      # loaded models stay in memory until unloaded in Settings or DocuMind quits

# Models DocuMind loaded with "stay loaded forever". Kept in a small file, so that if DocuMind
# crashes instead of quitting, they are still unloaded the next time it quits.
_kept_lock = threading.Lock()
_kept_cache = None


def _kept_file() -> Path:
    from .appdata import data_dir
    return data_dir() / "kept_models.json"


def kept_models() -> set:
    global _kept_cache
    with _kept_lock:
        if _kept_cache is None:
            try:
                _kept_cache = set(json.loads(_kept_file().read_text()))
            except (OSError, ValueError):
                _kept_cache = set()
        return set(_kept_cache)


def _save_kept(models: set):
    global _kept_cache
    _kept_cache = set(models)
    try:
        path = _kept_file()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(models)))
        os.replace(tmp, path)
    except OSError:
        pass


def remember_kept(model: str):
    """A model was loaded (or used) with keep_alive -1: note it so quitting unloads it."""
    if model in kept_models():
        return
    with _kept_lock:
        _save_kept((_kept_cache or set()) | {model})


def forget_kept(model: str):
    with _kept_lock:
        if _kept_cache is not None and model in _kept_cache:
            _save_kept(_kept_cache - {model})


def release_kept(url: str):
    """DocuMind is quitting: unload every model it kept loaded, so Ollama's normal keep-alive
    applies to anything loaded after it (DocuMind never changes Ollama's own settings)."""
    for model in kept_models():
        try:
            unload(url, model)
        except Exception:
            pass
    with _kept_lock:
        _save_kept(set())


def load(url: str, model: str, category: str, context: int) -> None:
    """Load a model into memory now, so the next answer doesn't wait for it."""
    base = url.rstrip("/")
    if category == "embedding":
        r = httpx.post(f"{base}/api/embed", json={"model": model, "input": "DocuMind", "keep_alive": LOAD_KEEP_ALIVE}, timeout=300)
    else:
        # the same window DocuMind uses for answers, or Ollama would load the model again later
        r = httpx.post(f"{base}/api/generate", json={"model": model, "keep_alive": LOAD_KEEP_ALIVE,
                                                     "options": {"num_ctx": int(context)}}, timeout=300)
    if r.status_code < 400:
        remember_kept(model)
    if r.status_code == 404:
        raise RuntimeError(f"{model} isn't downloaded yet. Download it first.")
    if r.status_code >= 400:
        detail = r.text[:200]
        if "memory" in detail.lower():
            raise RuntimeError(f"Not enough free memory to load {model}. Unload another model or close some apps.")
        raise RuntimeError(f"Ollama couldn't load {model}: {detail}")


def unload(url: str, model: str) -> None:
    """Free a model's memory now."""
    forget_kept(model)
    base = url.rstrip("/")
    r = httpx.post(f"{base}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
    if r.status_code >= 400:   # embedding models don't generate text: unload through /api/embed
        httpx.post(f"{base}/api/embed", json={"model": model, "input": [], "keep_alive": 0}, timeout=30)


_caps_cache: dict = {}


def jobs_of(url: str, model: str) -> set:
    """The jobs a model does for DocuMind: {"llm", "vision", "embedding"}. Models on DocuMind's list
    (and ones the user added) use their listed role: a vision model like qwen3-vl only reads images,
    even though Ollama says it can also write text. Other models: Ollama's capabilities."""
    entry = models_list.find(model)
    if entry:
        if entry["category"] == "embedding":
            return {"embedding"}
        if entry["category"] == "vision":
            return {"vision"}
        return {"llm", "vision"} if entry.get("vision") else {"llm"}
    if model not in _caps_cache:
        _caps_cache[model] = capabilities(url, model)
    caps = _caps_cache[model]
    out = set()
    if "embedding" in caps:
        out.add("embedding")
    if "completion" in caps:
        out.add("llm")
    if "vision" in caps:
        out.add("vision")
    return out


# ---- the user's chosen models: loaded by them in Settings, loaded again when DocuMind next opens
CHOSEN_ORDER = ("llm", "vision", "embedding")


def _chosen_file() -> Path:
    from .appdata import data_dir
    return data_dir() / "chosen_models.json"


def chosen_models() -> dict:
    """{"llm": model, "vision": model, "embedding": model}: what the user last loaded for each job.
    Empty on first use: nothing is loaded automatically until the user loads models themselves."""
    try:
        data = json.loads(_chosen_file().read_text())
        return {k: v for k, v in data.items() if k in CHOSEN_ORDER and isinstance(v, str) and v}
    except (OSError, ValueError, AttributeError):
        return {}


def _save_chosen(chosen: dict):
    try:
        path = _chosen_file()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(chosen, indent=1))
        os.replace(tmp, path)
    except OSError:
        pass


def choose(url: str, model: str):
    """The user loaded `model`: it becomes their choice for every job it does."""
    chosen = chosen_models()
    for job in jobs_of(url, model):
        chosen[job] = model
    _save_chosen(chosen)


def unchoose(model: str):
    """The user unloaded `model`: don't load it automatically any more."""
    chosen = chosen_models()
    _save_chosen({job: m for job, m in chosen.items() if not same_model(m, model)})


def unload_replaced(url: str, model: str) -> list:
    """Keep one model per job (LLM, vision, embedding) in memory. After `model` is loaded, unload any
    other loaded model that shares a job with it and whose every job another loaded model now does.
    A model still needed for one of its jobs stays (e.g. Qwen 3.5 reading images for a new LLM)."""
    mine = jobs_of(url, model)
    removed = []
    if not mine:
        return removed
    current = {m["model"]: jobs_of(url, m["model"]) for m in loaded(url)}
    current.setdefault(model, mine)
    for other in [m for m in current if not same_model(m, model)]:
        theirs = current.get(other) or set()
        if not theirs or not (theirs & mine):
            continue
        others = set().union(*[j for m, j in current.items() if m != other]) if len(current) > 1 else set()
        if theirs <= others:
            try:
                unload(url, other)
                removed.append(other)
                current.pop(other, None)
            except httpx.HTTPError:
                pass
    return removed


def installed_sizes(url: str) -> dict:
    """{model name: size in bytes} for every downloaded model."""
    r = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=5)
    r.raise_for_status()
    return {_base(m.get("name") or m.get("model")): int(m.get("size") or 0) for m in r.json().get("models", [])}


def delete_model(url: str, model: str) -> None:
    """Remove a model's files from Ollama (unloading it first)."""
    base = url.rstrip("/")
    try:
        unload(url, model)
    except httpx.HTTPError:
        pass
    r = httpx.request("DELETE", f"{base}/api/delete", json={"model": model}, timeout=60)
    if r.status_code == 404:
        return                      # already gone
    if r.status_code >= 400:
        raise RuntimeError(f"Ollama couldn't remove {model}: {r.text[:200]}")
