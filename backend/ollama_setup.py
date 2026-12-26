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
             "qwen3-vl:8b": 6.1, "qwen3-vl:4b": 3.3, "qwen3-vl:4b-thinking": 3.3, "nomic-embed-text": 0.3}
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


# DocuMind keeps an LLM, a vision model and an embedding model loaded together, so Ollama must allow
# at least this many models in memory. The Ollama app on a Mac starts its server with a limit of 1,
# so DocuMind runs Ollama's server itself (with the limit set) while it is open, and puts things back
# as they were when it quits.
MODELS_LIMIT = 3


def _server_binary(path: Path):
    """The `ollama` command inside an install (the Mac app bundle, the Windows folder)."""
    if SYSTEM == "Darwin" and path.suffix == ".app":
        inner = path / "Contents" / "Resources" / "ollama"
        return inner if inner.exists() else None
    if SYSTEM == "Windows" and path.name == "ollama app.exe":
        inner = path.with_name("ollama.exe")
        return inner if inner.exists() else None
    return path


def _restore_file() -> Path:
    from .appdata import data_dir
    return data_dir() / "ollama_restore.json"


def _quiet(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


def _serve_pids() -> list:
    """Process ids of running `ollama serve` servers (Mac and Linux)."""
    r = _quiet(["pgrep", "-f", "ollama serve"])
    return [int(p) for p in (r.stdout.split() if r and r.returncode == 0 else []) if p.isdigit()]


def _app_running() -> bool:
    """Is the Ollama desktop app (menu bar / tray app) running?"""
    if SYSTEM == "Darwin":
        r = _quiet(["pgrep", "-x", "Ollama"])
        return bool(r and r.returncode == 0)
    if SYSTEM == "Windows":
        r = _quiet(["tasklist", "/FI", "IMAGENAME eq ollama app.exe", "/NH"])
        return bool(r and "ollama app.exe" in r.stdout.lower())
    return False


def server_limit():
    """How many models the running Ollama server may keep loaded: a number, or None when it uses
    Ollama's own default (several models) or the setting can't be read (e.g. a system service)."""
    import re
    if SYSTEM == "Windows":
        value = os.environ.get("OLLAMA_MAX_LOADED_MODELS")   # the tray app reads the user's environment
        return int(value) if value and value.strip().isdigit() else None
    for pid in _serve_pids():
        env = ""
        if SYSTEM == "Darwin":
            r = _quiet(["ps", "eww", "-o", "command=", "-p", str(pid)])
            env = r.stdout if r else ""
        else:
            try:
                env = Path(f"/proc/{pid}/environ").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            except OSError:
                continue
        m = re.search(r"OLLAMA_MAX_LOADED_MODELS=(\d+)", env)
        if m:
            return int(m.group(1))
    return None


def _stop_ollama():
    """Stop the Ollama app and its server (only this user's processes)."""
    if SYSTEM == "Windows":
        _quiet(["taskkill", "/F", "/IM", "ollama app.exe"])
        _quiet(["taskkill", "/F", "/IM", "ollama.exe"])
    else:
        if SYSTEM == "Darwin":
            _quiet(["pkill", "-x", "Ollama"])
        _quiet(["pkill", "-f", "ollama serve"])


def _wait(url: str, running: bool, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if bool(version(url)) == running:
            return True
        time.sleep(0.3)
    return False


def _start_server(url: str, path: Path, wait_seconds: float):
    """Run `ollama serve` with the models limit set. Returns its process id, or an error message."""
    binary = _server_binary(path)
    if not binary:
        return None, "Couldn't find Ollama's server inside the Ollama app."
    env = {**os.environ, "OLLAMA_MAX_LOADED_MODELS": str(MODELS_LIMIT)}
    from .appdata import data_dir
    try:
        log = open(data_dir() / "ollama-server.log", "ab")
        if SYSTEM == "Windows":
            flags = 0x00000008 | 0x00000200 | 0x08000000  # detached, own process group, no window
            proc = subprocess.Popen([str(binary), "serve"], env=env, creationflags=flags,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        else:
            proc = subprocess.Popen([str(binary), "serve"], env=env, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    except OSError as e:
        return None, f"Couldn't start Ollama: {e}"
    if not _wait(url, True, wait_seconds):
        return None, "Ollama didn't start. Open the Ollama app yourself, then try again."
    return proc.pid, None


def _remember_restore(pid, before: dict):
    """Note the server DocuMind started and how Ollama was before (app / own server and its limit /
    not running), so quitting can put it back, even after a crash."""
    try:
        _restore_file().write_text(json.dumps({"pid": pid, "before": before}))
    except OSError:
        pass


def _put_back(url: str, path, before: dict):
    """Start Ollama again the way the user had it: the Ollama app (with its own limit), or their own
    `ollama serve` with the limit it had. Not running before: leave it stopped."""
    kind = before.get("kind")
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    win_flags = 0x00000008 | 0x00000200 | 0x08000000      # detached, own process group, no window
    try:
        if kind == "app" and path:
            if SYSTEM == "Darwin" and path.suffix == ".app":
                subprocess.Popen(["open", "-g", "-a", str(path)], **quiet)   # -g: in the background
            elif SYSTEM == "Windows":
                app = path if path.name == "ollama app.exe" else path.with_name("ollama app.exe")
                subprocess.Popen([str(app)], creationflags=win_flags, **quiet)
        elif kind == "serve" and path:
            binary = _server_binary(path)
            if binary:
                env = dict(os.environ)
                env.pop("OLLAMA_MAX_LOADED_MODELS", None)
                if before.get("limit") is not None:
                    env["OLLAMA_MAX_LOADED_MODELS"] = str(before["limit"])
                if SYSTEM == "Windows":
                    subprocess.Popen([str(binary), "serve"], env=env, creationflags=win_flags, **quiet)
                else:
                    subprocess.Popen([str(binary), "serve"], env=env, start_new_session=True, **quiet)
    except OSError:
        pass


_start_lock = threading.Lock()


def start(url: str, wait_seconds: float = 20) -> dict:
    with _start_lock:        # the app opening and "Start Ollama" at once must not start two servers
        return _start(url, wait_seconds)


def _start(url: str, wait_seconds: float = 20) -> dict:
    """Make sure Ollama is running and allows MODELS_LIMIT models in memory. Starts Ollama's server
    (with the limit) if it isn't running; restarts it if it is running with a lower limit (the Mac
    app's default is 1). A limit that is already high enough, or can't be read, is left alone."""
    path = find_ollama()
    running = bool(version(url))
    if running:
        limit = server_limit()
        if limit is None or limit == 0 or limit >= MODELS_LIMIT:
            return {"ok": True, "limit": limit, "restarted": False}
        if not path:
            return {"ok": True, "limit": limit, "restarted": False,
                    "message": f"Ollama keeps only {limit} model(s) loaded at a time."}
        reopen_app = _app_running()
        before = {"kind": "app" if reopen_app else "serve", "limit": limit}
        _stop_ollama()
        if not _wait(url, False, 10):
            # e.g. a system service this user can't restart: carry on with its limit
            return {"ok": True, "limit": limit, "restarted": False,
                    "message": f"Ollama keeps only {limit} model(s) loaded at a time and couldn't be restarted."}
    else:
        if not path:
            return {"ok": False, "message": "Ollama isn't installed yet."}
        reopen_app = False
        before = {"kind": "none", "limit": None}
    pid, error = _start_server(url, path, wait_seconds)
    if error:
        if running:
            _put_back(url, path, before)   # put the user's Ollama back as it was
        return {"ok": False, "message": error}
    _remember_restore(pid, before)
    return {"ok": True, "limit": MODELS_LIMIT, "restarted": running}


def restore(url: str = None):
    """DocuMind is quitting: stop the Ollama server it started and put Ollama back exactly as the user
    had it (the app, their own server with its limit, or not running). Nothing to do if DocuMind
    didn't start or restart Ollama."""
    try:
        info = json.loads(_restore_file().read_text())
    except (OSError, ValueError):
        return
    try:
        _restore_file().unlink()
    except OSError:
        pass
    pid = info.get("pid")
    if pid:
        try:
            if SYSTEM == "Windows":
                _quiet(["taskkill", "/F", "/PID", str(pid)])
            else:
                import signal
                os.kill(int(pid), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    before = info.get("before") or {"kind": "app" if info.get("reopen_app") else "none"}
    if before.get("kind") in ("app", "serve"):
        # DocuMind is closing and is stopped shortly after this; a small helper outlives it, waits for
        # the server to stop (the port must be free) and starts the user's Ollama again.
        _spawn_put_back(url or "http://localhost:11434", before)


def _spawn_put_back(url: str, before: dict):
    import sys
    payload = json.dumps({"url": url, "before": before})
    if getattr(sys, "frozen", False):          # the packaged engine
        cmd = [sys.executable, "--put-back-ollama", payload]
    else:                                       # running from source
        script = Path(__file__).resolve().parent.parent / "desktop_backend.py"
        cmd = [sys.executable, str(script), "--put-back-ollama", payload]
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    try:
        if SYSTEM == "Windows":
            subprocess.Popen(cmd, creationflags=0x00000008 | 0x00000200 | 0x08000000, **quiet)
        else:
            subprocess.Popen(cmd, start_new_session=True, **quiet)
    except OSError:
        _put_back(url, find_ollama(), before)    # couldn't start the helper: try right away


def put_back_after_quit(payload: str):
    """The helper's job: wait until DocuMind's Ollama server has stopped, then put the user's back."""
    try:
        info = json.loads(payload)
    except ValueError:
        return
    url = info.get("url") or "http://localhost:11434"
    _wait(url, False, 15)
    time.sleep(0.5)
    _put_back(url, find_ollama(), info.get("before") or {})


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
             "total": m.get("size") or 0, "vram": m.get("size_vram") or 0,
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
    restore(url)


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
            raise NotEnoughMemory(model)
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


def replaced_by(url: str, model: str, in_memory: list = None) -> list:
    """The loaded models that loading `model` replaces: they share a job with it, and every job of
    theirs is done by another loaded model once `model` is in. A model still needed for one of its
    jobs stays (e.g. Qwen 3.5 reading images for a new LLM)."""
    mine = jobs_of(url, model)
    if not mine:
        return []
    current = {m["model"]: jobs_of(url, m["model"]) for m in (in_memory if in_memory is not None else loaded(url))}
    current.setdefault(model, mine)
    out = []
    for other in [m for m in current if not same_model(m, model)]:
        theirs = current.get(other) or set()
        if not theirs or not (theirs & mine):
            continue
        others = set().union(*[j for m, j in current.items() if m != other]) if len(current) > 1 else set()
        if theirs <= others:
            out.append(other)
            current.pop(other, None)
    return out


def unload_replaced(url: str, model: str) -> list:
    """Keep one model per job (LLM, vision, embedding) in memory: after `model` is loaded, unload
    the models it replaced."""
    removed = []
    for other in replaced_by(url, model):
        try:
            unload(url, other)
            removed.append(other)
        except httpx.HTTPError:
            pass
    return removed


# ---- "Not enough memory": checked before a model loads, and where Ollama put it after
class NotEnoughMemory(RuntimeError):
    def __init__(self, model: str, need: int = 0, have: int = 0, kind: str = ""):
        self.model, self.need, self.have, self.kind = model, need, have, kind
        super().__init__(f"Not enough memory to load {model}.")

    def detail(self) -> dict:
        from . import gpu_memory
        return {"code": "not_enough_memory", "model": self.model, "kind": self.kind,
                "message": "Choose different models or models with less parameters and try loading again.",
                "need": gpu_memory.gb(self.need) if self.need else None,
                "available": gpu_memory.gb(self.have) if self.have else None}


_measured: dict = {}      # (model, window) -> memory Ollama really used, to estimate better next time


def check_fits(url: str, model: str, context: int) -> None:
    """Raise NotEnoughMemory if `model`, with the models that stay loaded beside it, needs more than
    the GPU may use (or, without a GPU, more than the free memory)."""
    from . import gpu_memory
    in_memory = loaded(url)
    if any(same_model(m["model"], model) for m in in_memory):
        return                                   # already in memory
    leaving = set(replaced_by(url, model, in_memory))
    staying = [m for m in in_memory if m["model"] not in leaving]
    size = installed_sizes(url).get(_base(model), 0)
    need = _measured.get((_base(model), int(context))) or gpu_memory.needed(url, model, size, context)
    room = gpu_memory.budget()
    if room["bytes"] <= 0:
        return                                   # couldn't tell: let Ollama decide
    if room["gpu"]:
        total = need + sum(m["total"] for m in staying)
        if total > room["bytes"]:
            raise NotEnoughMemory(model, total, room["bytes"], room["kind"])
    else:
        freed = sum(m["total"] for m in in_memory if m["model"] in leaving)
        if need > room["bytes"] + freed:
            raise NotEnoughMemory(model, need, room["bytes"] + freed, room["kind"])


def check_on_gpu(url: str, model: str, context: int) -> None:
    """After loading: on a GPU computer, Ollama runs whatever doesn't fit on the much slower CPU.
    If that happened, unload it again and raise NotEnoughMemory."""
    from . import gpu_memory
    room = gpu_memory.budget()
    now = loaded(url)
    for m in now:
        if same_model(m["model"], model) and m["total"]:
            _measured[(_base(model), int(context))] = m["total"]
            if room["gpu"] and m["vram"] < m["total"] * 0.99:
                try:
                    unload(url, model)
                except httpx.HTTPError:
                    pass
                # what everything needed, and what the GPU really held
                raise NotEnoughMemory(model, sum(x["total"] for x in now), sum(x["vram"] for x in now), room["kind"])
            return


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
