"""DocuMind's Models List: every offline (Ollama) model DocuMind knows, by category.

Categories:
    "llm"        answers questions (some also read images, see "vision")
    "vision"     describes photos without text and reads chart screenshots
    "embedding"  turns passages and questions into vectors for search

Each entry carries a "source" flag:
    SOURCE_LISTED  ("documind_listed")  models DocuMind offers out of the box (listed below)
    SOURCE_ADDED   ("user_added")       models the user already had in Ollama and added to DocuMind

Separately, downloaded_models.json records every model DocuMind itself downloaded that was NOT on the
computer before ("downloaded_by_documind"). Only those are offered for removal when DocuMind is
uninstalled, so models the user had before DocuMind are never touched, even ones in the list above.

The user's additions are saved in models.json in DocuMind's data folder, so "Delete all my data"
removes them. Removing an added model only takes it off DocuMind's list; Ollama keeps the files.
"""
import json
import os
import threading

from . import appdata

SOURCE_LISTED = "documind_listed"
SOURCE_ADDED = "user_added"
CATEGORIES = ("llm", "vision", "embedding")

# weights_gb: memory for the model itself; cache_per_1k_gb: extra memory per 1,000 tokens of window.
# download_gb: approximate download size. min_ram_gb: smallest computer it runs well on.
# vision: the LLM also reads images, so it can be its own image model.
# query_prefix / passage_prefix: text the embedding model was trained to expect before each input.
DOCUMIND_MODELS_LIST = [
    # ---- LLMs
    {"id": "qwen3.5:9b", "category": "llm", "label": "Qwen 3.5 9B", "vision": True,
     "note": "reads photos too", "download_gb": 6.6, "weights_gb": 6.6, "cache_per_1k_gb": 0.07, "min_ram_gb": 16},
    {"id": "qwen3.5:4b", "category": "llm", "label": "Qwen 3.5 4B", "vision": True,
     "note": "reads photos too, lighter", "download_gb": 3.4, "weights_gb": 3.4, "cache_per_1k_gb": 0.05, "min_ram_gb": 8},
    {"id": "qwen3.5:2b", "category": "llm", "label": "Qwen 3.5 2B", "vision": True,
     "note": "reads photos too, lightest", "download_gb": 2.7, "weights_gb": 2.7, "cache_per_1k_gb": 0.04, "min_ram_gb": 8},
    {"id": "gemma4:12b", "category": "llm", "label": "Gemma 4 12B", "vision": True,
     "note": "reads photos too", "download_gb": 7.7, "weights_gb": 7.7, "cache_per_1k_gb": 0.10, "min_ram_gb": 16},
    {"id": "gemma3:4b", "category": "llm", "label": "Gemma 3 4B", "vision": True,
     "note": "reads photos too, lighter", "download_gb": 3.4, "weights_gb": 3.4, "cache_per_1k_gb": 0.08, "min_ram_gb": 8},
    {"id": "llama3.1:8b", "category": "llm", "label": "Llama 3.1 8B", "vision": False,
     "note": "text only", "download_gb": 4.9, "weights_gb": 4.9, "cache_per_1k_gb": 0.125, "min_ram_gb": 16},
    {"id": "llama3.2:3b", "category": "llm", "label": "Llama 3.2 3B", "vision": False,
     "note": "text only, lighter", "download_gb": 2.0, "weights_gb": 2.0, "cache_per_1k_gb": 0.11, "min_ram_gb": 8},
    {"id": "phi4-mini:3.8b", "category": "llm", "label": "Phi-4 mini 3.8B", "vision": False,
     "note": "text only, lighter", "download_gb": 2.5, "weights_gb": 2.5, "cache_per_1k_gb": 0.10, "min_ram_gb": 8},
    # ---- Vision models (separate image models, for LLMs that can't read images)
    {"id": "qwen3-vl:8b", "category": "vision", "label": "Qwen3-VL 8B",
     "note": "more accurate", "download_gb": 6.1, "weights_gb": 6.1, "cache_per_1k_gb": 0.14, "min_ram_gb": 16},
    {"id": "qwen3-vl:4b", "category": "vision", "label": "Qwen3-VL 4B",
     "note": "lighter", "download_gb": 3.3, "weights_gb": 3.3, "cache_per_1k_gb": 0.14, "min_ram_gb": 8},
    {"id": "gemma3:4b", "category": "vision", "label": "Gemma 3 4B",
     "note": "lighter", "download_gb": 3.4, "weights_gb": 3.4, "cache_per_1k_gb": 0.08, "min_ram_gb": 8},
    # ---- Embedding models
    {"id": "nomic-embed-text", "category": "embedding", "label": "Nomic Embed",
     "note": "fast, small", "download_gb": 0.3, "weights_gb": 0.3, "cache_per_1k_gb": 0.0, "min_ram_gb": 8,
     "query_prefix": "search_query: ", "passage_prefix": "search_document: "},
    {"id": "embeddinggemma:300m", "category": "embedding", "label": "EmbeddingGemma 300M",
     "note": "more accurate", "download_gb": 0.6, "weights_gb": 0.6, "cache_per_1k_gb": 0.0, "min_ram_gb": 8,
     "query_prefix": "task: search result | query: ", "passage_prefix": "title: none | text: "},
    {"id": "qwen3-embedding:0.6b", "category": "embedding", "label": "Qwen3 Embedding 0.6B",
     "note": "best for many languages", "download_gb": 0.6, "weights_gb": 0.7, "cache_per_1k_gb": 0.0, "min_ram_gb": 8,
     "query_prefix": "Instruct: Given a question, retrieve passages that answer it\nQuery: ", "passage_prefix": ""},
    {"id": "mxbai-embed-large", "category": "embedding", "label": "mxbai Embed Large",
     "note": "good for English", "download_gb": 0.7, "weights_gb": 0.7, "cache_per_1k_gb": 0.0, "min_ram_gb": 8,
     "query_prefix": "Represent this sentence for searching relevant passages: ", "passage_prefix": ""},
]
for _m in DOCUMIND_MODELS_LIST:
    _m["source"] = SOURCE_LISTED

_lock = threading.Lock()


def _path():
    return appdata.data_dir() / "models.json"


def added_models() -> list:
    """Models the user added (each: id, category, vision, source=user_added)."""
    try:
        items = json.loads(_path().read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    return [i for i in items if isinstance(i, dict) and i.get("id") and i.get("category") in CATEGORIES]


def _save(items):
    path = _path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=2))
    os.replace(tmp, path)


def all_models() -> list:
    """DocuMind's Models List: the listed models, then the ones the user added (flagged by source)."""
    return [dict(m) for m in DOCUMIND_MODELS_LIST] + added_models()


def find(model_id: str, category: str = None):
    for m in all_models():
        if m["id"] == model_id and (category is None or m["category"] == category):
            return m
    return None


def is_listed(model_id: str, category: str) -> bool:
    return any(m["id"] == model_id and m["category"] == category for m in DOCUMIND_MODELS_LIST)


def add(model_id: str, category: str, vision: bool = False, label: str = "") -> dict:
    if category not in CATEGORIES:
        raise ValueError("Unknown category.")
    with _lock:
        items = added_models()
        if is_listed(model_id, category) or any(i["id"] == model_id and i["category"] == category for i in items):
            raise ValueError(f"{model_id} is already in the list.")
        entry = {"id": model_id, "category": category, "label": label or model_id, "vision": bool(vision),
                 "note": "added by you", "source": SOURCE_ADDED}
        items.append(entry)
        _save(items)
        return entry


def remove(model_id: str, category: str) -> bool:
    """Take a model the user added off the list. Listed models can't be removed."""
    with _lock:
        items = added_models()
        kept = [i for i in items if not (i["id"] == model_id and i["category"] == category)]
        if len(kept) == len(items):
            return False
        _save(kept)
        return True


def sees_images(model_id: str) -> bool:
    """Whether a model can read images itself (listed as such, added as such, or a known family)."""
    for m in all_models():
        if m["id"] == model_id and (m.get("vision") or m["category"] == "vision"):
            return True
    return (model_id or "").lower().startswith(("qwen3.5", "qwen3-vl", "gemma3:4b", "gemma3:12b", "gemma3:27b",
                                                "gemma4", "llava", "llama3.2-vision", "mistral-small3"))


def prefixes(model_id: str):
    m = find(model_id, "embedding")
    if not m:
        return "", ""
    return m.get("query_prefix", ""), m.get("passage_prefix", "")


# ---------------------------------------------------------------- models DocuMind downloaded

DOWNLOADED_BY_DOCUMIND = "downloaded_by_documind"


def _downloads_path():
    return appdata.data_dir() / "downloaded_models.json"


def downloaded_by_documind() -> list:
    """Models DocuMind downloaded that weren't on the computer before: [{"id", "downloaded_at"}]."""
    try:
        items = json.loads(_downloads_path().read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    return [i for i in items if isinstance(i, dict) and i.get("id")]


def record_download(model_id: str) -> None:
    import time
    with _lock:
        items = downloaded_by_documind()
        if any(i["id"] == model_id for i in items):
            return
        items.append({"id": model_id, DOWNLOADED_BY_DOCUMIND: True,
                      "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        path = _downloads_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=2))
        os.replace(tmp, path)


def forget_downloads(model_ids) -> None:
    with _lock:
        items = [i for i in downloaded_by_documind() if i["id"] not in set(model_ids)]
        path = _downloads_path()
        path.write_text(json.dumps(items, indent=2))
