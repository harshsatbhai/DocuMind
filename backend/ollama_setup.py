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

SYSTEM = platform.system()  # "Darwin", "Windows" or "Linux"

# Approximate download sizes, used until Ollama reports the real ones and for the disk-space check.
APPROX_GB = {"qwen3.5:9b": 6.6, "qwen3.5:4b": 3.4, "llama3.1:8b": 4.9, "llama3.2:3b": 2.0,
             "qwen3-vl:8b": 6.1, "qwen3-vl:4b": 3.3, "nomic-embed-text": 0.3}
DEFAULT_GB = 5.0
SPARE_GB = 1.0          # keep at least this much free space after downloading
RETRIES = 3             # reconnect attempts when the connection drops mid-download


def role_of(model: str) -> str:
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

    def __init__(self, url: str, models: list):
        self.url = url.rstrip("/")
        self.items = [{"model": m, "role": role_of(m), "status": "waiting",
                       "total": int(APPROX_GB.get(m, DEFAULT_GB) * 1e9), "completed": 0, "error": None}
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
                approx = int(APPROX_GB.get(item["model"], DEFAULT_GB) * 1e9)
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
        need = sum(APPROX_GB.get(m, DEFAULT_GB) for m in models)
        free = free_gb()
        if free < need + SPARE_GB:
            raise RuntimeError(f"Not enough free disk space: the models need about {need:.0f} GB "
                               f"and {free:.1f} GB is free. Free up some space and try again.")
        _current = Download(url, models)
        _current.thread.start()
        return _current.snapshot()


def cancel_download():
    if _current and not _current.finished:
        _current.cancelled.set()


def download_status():
    return _current.snapshot() if _current else None
