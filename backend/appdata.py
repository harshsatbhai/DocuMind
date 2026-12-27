"""Where DocuMind keeps its data, and the user's settings.

Desktop app: the Tauri shell passes --data-dir (the OS app-data folder), which the launcher puts in
DOCUMIND_DATA_DIR. Everything DocuMind stores (SQLite database, settings) lives there, on the
user's own computer:
    macOS    ~/Library/Application Support/com.documind.app
    Windows  %APPDATA%\\com.documind.app
    Linux    ~/.local/share/com.documind.app
"""
import json
import re
import os
import sys
import threading
from pathlib import Path

DESKTOP = bool(os.environ.get("DOCUMIND_TOKEN"))  # set by the desktop launcher only


def data_dir() -> Path:
    env = os.environ.get("DOCUMIND_DATA_DIR")
    if env:
        path = Path(env)
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / "com.documind.app"
    elif sys.platform.startswith("win"):
        path = Path(os.environ.get("APPDATA", Path.home())) / "com.documind.app"
    else:
        path = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "com.documind.app"
    path.mkdir(parents=True, exist_ok=True)
    return path


def total_ram_gb() -> float:
    """Physical memory of this computer in GB (DOCUMIND_RAM_GB overrides it, for testing)."""
    if os.environ.get("DOCUMIND_RAM_GB"):
        return float(os.environ["DOCUMIND_RAM_GB"])
    try:
        if sys.platform.startswith("win"):
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 1024 ** 3
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3  # macOS, Linux
    except Exception:
        return 0.0  # unknown: treat as a normal computer


RAM_GB = total_ram_gb()
LOW_MEMORY = 0 < RAM_GB <= 9  # 8 GB computers (they report a little under 8)
CONTEXT_CHOICES = ("16384", "32768", "65536", "131072", "262144")   # 16K everyday; bigger windows read more at once
# Image model for photos without text (products, charts, scenes). Runs only on this computer.
# "same": the chat model reads the photos itself (for chat models that see images, like Qwen 3.5).
VISION_CHOICES = ("same", "off", "qwen3-vl:4b-thinking")
THINKING_CHOICES = ("auto", "on", "off")
# Thinking depth: reasoning tokens a model may use before answering (Standard, Deep, Maximum).
THINK_BUDGET_CHOICES = ("4096", "8192", "16384")
# Vision model context window (a separate vision model; "Same as LLM" uses the LLM's window).
VISION_CONTEXT_CHOICES = ("8192", "16384", "32768")
# Lighter models suggested (with a warning in Settings) when the defaults are too heavy for this computer.
LIGHT_MODELS = {"ollama_chat_model": "qwen3.5:4b", "ollama_context": "16384", "ollama_vision_model": "same"}

DEFAULT_SETTINGS = {
    # The desktop app is offline and private by default: every model runs on this computer through
    # Ollama. Online AI (NVIDIA) is an opt-in in Settings. The web version has no Ollama, so it
    # keeps NVIDIA (its key comes from the server's environment).
    "provider": "ollama" if DESKTOP else "nvidia",   # "ollama" (local) or "nvidia" (cloud)
    "nvidia_api_key": "",
    "nvidia_vision": "on",                    # online image analysis; "off" keeps photos on this computer
    "redact_secrets": "on",                   # online: hide passwords, API keys and card numbers from NVIDIA
    "secrets_in_answers": "masked",           # "masked" (••••mPq3) or "full": how hidden values show in answers
    "ollama_url": "http://localhost:11434",
    # DocuMind's default local models: thinking models for answers and images (about 7 GB to
    # download; all three fit in memory together on a 16 GB Mac, whose GPU may use ~10.7 GB).
    #   Qwen 3.5 4B            answers questions; thinks first when a question needs it
    #   Qwen3-VL 4B Thinking   reads photos, charts and pictures inside documents
    #   Nomic Embed            turns text into search vectors
    # 8 GB computers: Qwen 3.5 4B reads the images itself ("same"), so one model fits.
    "ollama_embed_model": "embeddinggemma:300m",   # more accurate search than Nomic, still small (0.6 GB)
    "ollama_chat_model": "qwen3.5:4b",
    "ollama_context": "32768",                # 32K recommended
    "ollama_vision_model": "same",            # Qwen 3.5 4B reads the images itself; "off" = no image analysis
    # Thinking (models that can reason before answering): "auto" = only for questions that need it
    # (analyze, compare, calculate, check...), never while indexing; "on" = every question; "off" = never.
    "thinking": "auto",
    "think_budget": "4096",
    "ollama_vision_context": "8192",  # the vision model's window: 8K (default), 16K, 32K           # Thinking depth: 4K (Standard), 8K (Deep), 16K (Maximum) reasoning tokens
}
_lock = threading.Lock()
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:]{0,120}$")


def _settings_path() -> Path:
    return data_dir() / "settings.json"


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    try:
        settings.update(json.loads(_settings_path().read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    if not settings.get("nvidia_api_key"):
        settings["nvidia_api_key"] = os.environ.get("NVIDIA_API_KEY", "")
    if str(settings.get("ollama_vision_context")) not in VISION_CONTEXT_CHOICES:
        settings["ollama_vision_context"] = DEFAULT_SETTINGS["ollama_vision_context"]
    if str(settings.get("ollama_context")) not in CONTEXT_CHOICES:
        settings["ollama_context"] = DEFAULT_SETTINGS["ollama_context"]   # e.g. 8K, which is no longer offered
    # DocuMind's old defaults (Llama 3.2 3B, Qwen3-VL 4B) are no longer offered: the new ones apply
    for key, old in RETIRED_CHOICES.items():
        if str(settings.get(key, "")).lower().replace(":latest", "") in old:
            settings[key] = DEFAULT_SETTINGS[key]
    return settings


RETIRED_CHOICES = {"ollama_chat_model": {"llama3.2:3b"}, "ollama_vision_model": {"qwen3-vl:4b"}}


def save_settings(changes: dict) -> dict:
    with _lock:
        current = load_settings()
        for key in DEFAULT_SETTINGS:
            if key in changes and changes[key] is not None:
                current[key] = str(changes[key]).strip()
        if current["provider"] not in ("nvidia", "ollama"):
            current["provider"] = DEFAULT_SETTINGS["provider"]
        if current["nvidia_vision"] not in ("on", "off"):
            current["nvidia_vision"] = "on"
        if current["redact_secrets"] not in ("on", "off"):
            current["redact_secrets"] = "on"
        if current["secrets_in_answers"] not in ("masked", "full"):
            current["secrets_in_answers"] = "masked"
        if current["ollama_context"] not in CONTEXT_CHOICES:
            current["ollama_context"] = DEFAULT_SETTINGS["ollama_context"]
        if current.get("thinking") not in THINKING_CHOICES:
            current["thinking"] = DEFAULT_SETTINGS["thinking"]
        if str(current.get("think_budget")) not in THINK_BUDGET_CHOICES:
            current["think_budget"] = DEFAULT_SETTINGS["think_budget"]
        if str(current.get("ollama_vision_context")) not in VISION_CONTEXT_CHOICES:
            current["ollama_vision_context"] = DEFAULT_SETTINGS["ollama_vision_context"]
        # "same", "off", or any Ollama model name (from DocuMind's Models List or added by the user)
        if current["ollama_vision_model"] not in VISION_CHOICES and not _MODEL_NAME.match(current["ollama_vision_model"]):
            current["ollama_vision_model"] = DEFAULT_SETTINGS["ollama_vision_model"]
        for key in ("ollama_chat_model", "ollama_embed_model"):
            if not _MODEL_NAME.match(current[key]):
                current[key] = DEFAULT_SETTINGS[key]
        path = _settings_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(current, indent=2))
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)  # the API key is only readable by this user
        except OSError:
            pass
        return current


def public_settings() -> dict:
    """Settings safe to send to the UI: the key itself is never returned, only whether one is set."""
    s = load_settings()
    key = s.pop("nvidia_api_key", "")
    s["nvidia_key_set"] = bool(key)
    s["nvidia_key_hint"] = f"…{key[-4:]}" if len(key) >= 8 else ""
    s["ram_gb"] = round(RAM_GB, 1)
    s["low_memory"] = LOW_MEMORY
    s["recommended"] = dict(LIGHT_MODELS) if LOW_MEMORY else {
        "ollama_chat_model": DEFAULT_SETTINGS["ollama_chat_model"],
        "ollama_context": DEFAULT_SETTINGS["ollama_context"],
        "ollama_vision_model": DEFAULT_SETTINGS["ollama_vision_model"]}
    s["defaults"] = {k: DEFAULT_SETTINGS[k] for k in ("ollama_chat_model", "ollama_context", "ollama_vision_model", "ollama_embed_model", "thinking", "think_budget", "ollama_vision_context")}
    return s


def images_dir() -> Path:
    """Copies of photos without text (resized), so the image model can look at them again when
    a question is about them. Named by the file's SHA-256, like the documents table."""
    path = data_dir() / "images"
    path.mkdir(parents=True, exist_ok=True)
    return path


def delete_settings():
    """Remove saved settings, including the NVIDIA API key; defaults apply again."""
    with _lock:
        for name in ("settings.json", "settings.tmp", "models.json", "models.tmp",
                     "chosen_models.json", "chosen_models.tmp"):
            try:
                (data_dir() / name).unlink()
            except FileNotFoundError:
                pass
