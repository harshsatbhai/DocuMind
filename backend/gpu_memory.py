"""How much memory models may use, and how much a model needs, so DocuMind can say "Not enough
memory" before Ollama tries (and fails, or silently runs part of the model on the slow CPU).

Budget:
- Apple Silicon: the GPU shares the Mac's memory, but macOS lets it use only part of it
  (about 2/3 of RAM up to 36 GB, 3/4 above; or the limit set with `sysctl iogpu.wired_limit_mb`).
- NVIDIA: the graphics card's own memory (all cards together), from nvidia-smi.
- Anything else (Intel Mac, AMD, no GPU): Ollama runs on the CPU, so free system memory counts.
"""
import os
import platform
import re
import shutil
import subprocess

import httpx

GB = 1024 ** 3


def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _total_ram() -> int:
    if platform.system() == "Darwin":
        v = _run(["sysctl", "-n", "hw.memsize"])
        return int(v) if v.isdigit() else 0
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def _free_ram() -> int:
    """Memory free for new work (bytes), like Activity Monitor's 'available'."""
    system = platform.system()
    if system == "Darwin":
        out = _run(["vm_stat"])
        page = re.search(r"page size of (\d+)", out)
        size = int(page.group(1)) if page else 16384
        pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{key}:\s+(\d+)", out)
            pages += int(m.group(1)) if m else 0
        return pages * size
    if system == "Linux":
        try:
            with open("/proc/meminfo") as f:
                m = re.search(r"MemAvailable:\s+(\d+) kB", f.read())
                return int(m.group(1)) * 1024 if m else 0
        except OSError:
            return 0
    if system == "Windows":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return int(ms.ullAvailPhys)
        except Exception:
            return 0
    return 0


def budget() -> dict:
    """{"kind": "apple" | "nvidia" | "cpu", "bytes": what models may use in all, "gpu": bool}."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        ram = _total_ram()
        wired = _run(["sysctl", "-n", "iogpu.wired_limit_mb"])
        if wired.isdigit() and int(wired) > 0:
            limit = int(wired) * 1024 * 1024
        else:
            limit = int(ram * (0.75 if ram > 36 * GB else 2 / 3))
        return {"kind": "apple", "bytes": limit, "gpu": True}
    smi = shutil.which("nvidia-smi")
    if smi:
        out = _run([smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        mib = [int(x) for x in re.findall(r"\d+", out)]
        if mib:
            return {"kind": "nvidia", "bytes": sum(mib) * 1024 * 1024, "gpu": True}
    return {"kind": "cpu", "bytes": _free_ram(), "gpu": False}


def _info(url: str, model: str) -> dict:
    try:
        r = httpx.post(f"{url.rstrip('/')}/api/show", json={"model": model}, timeout=10)
        return r.json() if r.status_code == 200 else {}
    except (httpx.HTTPError, ValueError):
        return {}


def needed(url: str, model: str, file_size: int, context: int) -> int:
    """Memory (bytes) Ollama needs for `model` with a `context`-token window: its weights, the
    conversation memory (KV cache) for that window, and working space."""
    info = (_info(url, model).get("model_info") or {})
    arch = info.get("general.architecture", "")
    get = lambda k: info.get(f"{arch}.{k}")
    layers, width = get("block_count"), get("embedding_length")
    heads = get("attention.head_count") or 0
    kv_heads = get("attention.head_count_kv") or heads
    if isinstance(kv_heads, list):
        kv_heads = max(kv_heads) if kv_heads else heads
    if isinstance(heads, list):
        heads = max(heads) if heads else 0
    window = min(int(context or 2048), int(get("context_length") or context or 2048))
    if layers and width and heads:
        key = get("attention.key_length") or width // heads
        value = get("attention.value_length") or width // heads
        # Hybrid models (Qwen 3.5, Qwen3-Next...) use full attention only every Nth layer; the
        # others keep a small fixed state, so only the full-attention layers grow with the window.
        interval = next((v for k, v in info.items() if k.endswith("full_attention_interval") and isinstance(v, int) and v > 1), 1)
        attn_layers = -(-int(layers) // interval)
        kv = attn_layers * window * int(kv_heads) * (int(key) + int(value)) * 2     # f16
    else:
        kv = int(file_size * 0.15)
    return int(file_size * 1.05) + kv + 400 * 1024 * 1024


def gb(n: int) -> str:
    return f"{n / GB:.1f} GB"
