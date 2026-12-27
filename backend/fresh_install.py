"""Every new download of DocuMind starts fresh: no chats, documents, settings or logs from before.

The desktop app passes an install ID: an identity of the app file on disk (its file number, size and
time), which is new for every downloaded or reinstalled copy. It's saved in the data folder. When
DocuMind opens with a different ID, the data belongs to another copy (an earlier install, or whoever
used DocuMind before), so it is erased before anything is shown.

In-app updates also replace the app file, so DocuMind marks an update just before installing it
(update_pending.json); the next start with that mark keeps the data.

Models downloaded in Ollama are never touched: they live in Ollama's own folder. Models the previous
copy kept loaded are freed first, so they don't stay in memory forever.
"""
import json
import os
import shutil
import time
from pathlib import Path

INSTALL_FILE = "install.json"
UPDATE_FILE = "update_pending.json"
UPDATE_VALID_SECONDS = 3 * 24 * 3600      # an update mark older than this no longer counts


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def mark_update(data_dir: Path) -> None:
    """Called just before an in-app update installs: the next start keeps the data."""
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / UPDATE_FILE).write_text(json.dumps({"at": time.time()}))


def _free_kept_models(data_dir: Path) -> None:
    """Unload the models the previous copy loaded with "keep alive forever"."""
    kept = _read(data_dir / "kept_models.json") or []
    if not kept:
        return
    settings = _read(data_dir / "settings.json") or {}
    url = (settings.get("ollama_url") or "http://localhost:11434").rstrip("/")
    try:
        import httpx
        for model in kept:
            try:
                httpx.post(f"{url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=5)
            except httpx.HTTPError:
                pass
    except Exception:
        pass


def _erase(data_dir: Path) -> None:
    for item in data_dir.iterdir():
        try:
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item)
            else:
                item.unlink()
        except OSError:
            pass


def check(data_dir: Path, install_id: str) -> bool:
    """True when the data was erased (or there was none) because this is a new copy of DocuMind."""
    if not install_id:
        return False
    data_dir.mkdir(parents=True, exist_ok=True)
    stored = (_read(data_dir / INSTALL_FILE) or {}).get("id")
    if stored == install_id:
        return False
    update = _read(data_dir / UPDATE_FILE) or {}
    updated = stored is not None and time.time() - float(update.get("at") or 0) < UPDATE_VALID_SECONDS
    if updated:
        # An in-app update replaced the app file: same user, same data.
        (data_dir / UPDATE_FILE).unlink(missing_ok=True)
    else:
        _free_kept_models(data_dir)
        _erase(data_dir)
    (data_dir / INSTALL_FILE).write_text(json.dumps({"id": install_id, "since": time.time()}))
    return not updated
