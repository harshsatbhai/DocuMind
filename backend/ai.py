"""AI providers: NVIDIA (cloud) or Ollama (local, private, offline).

Both speak the OpenAI-compatible API, so one client type serves both:
  NVIDIA  https://integrate.api.nvidia.com/v1   user's own API key   text leaves the computer
  Ollama  http://localhost:11434/v1             no key               everything stays on the computer

Embedding is the slow part of indexing, so batches are sent several at a time and retried with
backoff on rate limits (429), server errors and dropped connections.
"""
import base64
import json
import re
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import openai
from openai import DefaultHttpxClient, OpenAI

from . import appdata, models_list, privacy, redact
from .appdata import load_settings

NVIDIA_URL = os.environ.get("DOCUMIND_NVIDIA_URL", "https://integrate.api.nvidia.com/v1")  # override for tests
NVIDIA_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
NVIDIA_CHAT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
# Online image analysis. NVIDIA retires models from time to time, so a second model is tried
# automatically when the first one is no longer available.
# NVIDIA retires models often (both Nemotron Nano 12B VL and Llama 4 Maverick were gone by
# November 2026), so DocuMind doesn't rely on one name: it reads NVIDIA's public model list and
# uses the first of these that is offered, in this order of preference.
NVIDIA_VISION_MODELS = (
    "nvidia/nemotron-3.5-super-vl-120b-a12b",   # NVIDIA's current vision model (Oct 2026)
    "google/gemma-3-12b-it",
    "nvidia/nemotron-nano-12b-v2-vl",           # older names, in case they come back
    "meta/llama-4-maverick-17b-128e-instruct",
    "google/gemma-3-4b-it",
)
_nvidia_vision_ok = {"model": None}           # the one that answered last (for diagnostics)
_nvidia_catalog = {"ids": None, "at": 0.0}    # NVIDIA's model list, refreshed every 6 hours
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)

# ---- The LLM's window: DocuMind's setting, capped to the longest the model supports
# (e.g. Magistral 24B: 39K). From DocuMind's list, or what Ollama reports for the model.
_max_ctx_cache: dict = {}


def model_max_context(url: str, model: str):
    listed = models_list.max_context(model)
    if listed:
        return listed
    if model not in _max_ctx_cache:
        value = None
        try:
            r = httpx.post(f"{url.rstrip('/')}/api/show", json={"model": model}, timeout=5)
            info = (r.json().get("model_info") or {}) if r.status_code == 200 else {}
            value = next((int(v) for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)), None)
        except (httpx.HTTPError, ValueError):
            value = None
        if value is None:
            return None                       # Ollama unreachable: don't cache, try again next time
        _max_ctx_cache[model] = value
    return _max_ctx_cache[model]


def effective_context(settings=None) -> int:
    s = settings or appdata.load_settings()
    wanted = int(s.get("ollama_context") or 16384)
    top = model_max_context(s.get("ollama_url") or "http://localhost:11434", s.get("ollama_chat_model", ""))
    return min(wanted, top) if top else wanted


# ---- Thinking: models that can reason before answering (Qwen 3.5, Qwen3-VL Thinking, Nemotron...)
THINK_ROOM = 4096      # reasoning room while indexing pictures (and the Standard depth)
# Thinking depth (Settings): reasoning tokens allowed before an answer. Deeper needs a bigger window,
# since the reasoning shares it with the document text: Deep from 32K, Maximum from 64K.
DEPTH_MIN_WINDOW = {4096: 0, 8192: 32768, 16384: 65536}


def think_room(settings=None) -> int:
    """The reasoning tokens an answer may use: the Thinking depth setting, capped by the window."""
    s = settings or appdata.load_settings()
    try:
        wanted = int(s.get("think_budget") or THINK_ROOM)
    except (TypeError, ValueError):
        wanted = THINK_ROOM
    if s.get("provider") == "nvidia":
        return wanted if wanted in DEPTH_MIN_WINDOW else THINK_ROOM
    window = effective_context(s)
    for room in (16384, 8192, 4096):
        if room <= wanted and window >= DEPTH_MIN_WINDOW[room]:
            return room
    return THINK_ROOM


class Thought(str):
    """A piece of the model's reasoning while it streams (shown as "Thinking...", never as the answer)."""


# Questions worth reasoning about first: analysis, comparison, calculation, judgement, explanation,
# checks against rules. Plain look-ups ("How many people are on the team?", "What was the root
# cause?", "Where does the Calvin cycle take place?") are answered straight away.
_NEEDS_THINKING = re.compile(
    r"\b(analy[sz]\w*|summar\w*|review\w*|assess\w*|evaluat\w*|compar\w*|contrast\w*|differences?|versus|vs)\b"
    r"|\b(calculat\w*|comput\w*|estimat\w*|work\s+out|average|mean|percent\w*|ratio|growth|grew|increas\w*|decreas\w*"
    r"|trend\w*|forecast\w*|projection|step\s+by\s+step)\b|%"
    r"|\b(why|explain\w*|reasons?|reasoning|impact\w*|implicat\w*|risks?|pros|cons|recommend\w*|should|caused)\b"
    r"|\b(check|verify|validat\w*|consistent|inconsisten\w*|contradict\w*|complian\w*|allowed|permitted|violat\w*"
    r"|bugs?|problems?|issues?|gaps?)\b"
    r"|\b(each|every|split|break\s*down|longest|shortest|in\s+order)\b"
    r"|\bwhat\s+if\b|\bif\s+\w+\s+(misses|wants|sends|reaches|hits)\b", re.I)


def needs_thinking(question: str) -> bool:
    """Auto mode: reason first for questions that need it; long, many-part questions always do."""
    q = question or ""
    # "how many ... in 2025?", "30 hours a week: how much leave?": a figure to work with means a calculation
    sums = re.search(r"\bhow\s+(much|many)\b", q, re.I) and re.search(r"\d", q)
    return bool(_NEEDS_THINKING.search(q) or sums) or len(q.split()) > 30 or q.count("?") >= 2


def thinking_mode(settings=None) -> str:
    s = settings or appdata.load_settings()
    mode = s.get("thinking", "auto")
    return mode if mode in ("auto", "on", "off") else "auto"


def should_think(question: str, settings=None) -> bool:
    """Whether the answer to this question should be reasoned out first (DocuMind's Thinking setting).
    Only models that can think are asked to; indexing never thinks."""
    s = settings or appdata.load_settings()
    if s.get("provider") == "nvidia":
        return False          # online AI decides for itself (Thinking is an offline setting)
    mode = thinking_mode(s)
    if mode == "off":
        return False
    model = s.get("ollama_chat_model", "") if s.get("provider") == "ollama" else NVIDIA_CHAT_MODEL
    if s.get("provider") == "ollama" and not models_list.thinks(model):
        return False
    return mode == "on" or needs_thinking(question)
NVIDIA_REASONING_ROOM = 4096   # extra tokens for models that reason before answering
NVIDIA_ANSWER_REASONING = 16384   # online answers: Nemotron reasons as it sees fit, within this room


def _nvidia_models(cfg, fresh=False):
    """Model ids NVIDIA offers right now, or None if the list can't be read."""
    if not fresh and _nvidia_catalog["ids"] is not None and time.time() - _nvidia_catalog["at"] < 6 * 3600:
        return _nvidia_catalog["ids"]
    try:
        ids = {m.id for m in cfg["client"].models.list().data}
    except Exception:
        return None
    _nvidia_catalog.update(ids=ids, at=time.time())
    return ids


def nvidia_vision_candidates(cfg, fresh=False):
    """Image models to try, best first, among those NVIDIA currently offers."""
    available = _nvidia_models(cfg, fresh)
    return [m for m in NVIDIA_VISION_MODELS if available is None or m in available]

_clients: dict = {}
_clients_lock = threading.Lock()


class AIError(RuntimeError):
    """A provider problem worth showing to the user as-is."""


def _client(base_url: str, api_key: str) -> OpenAI:
    key = (base_url, api_key)
    with _clients_lock:
        if key not in _clients:
            extra = {}
            if not re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])[:/]", base_url):
                # an online AI: this computer's file paths never leave it
                extra["http_client"] = DefaultHttpxClient(event_hooks={"request": [privacy.clean_request]})
            _clients[key] = OpenAI(base_url=base_url, api_key=api_key or "none", max_retries=0, timeout=120, **extra)
        return _clients[key]


def _config(settings=None) -> dict:
    s = settings or load_settings()
    if s["provider"] == "ollama":
        base = s["ollama_url"].rstrip("/")
        return {
            "provider": "ollama", "client": _client(base + "/v1", "ollama"),
            "embed_model": s["ollama_embed_model"], "chat_model": s["ollama_chat_model"],
            "batch": 32, "parallel": 2, "extra": None, "attempts": 2, "url": base,
            "context": effective_context(s),
            "vision_model": _ollama_vision_model(s),
            "redact": False,  # nothing leaves the computer
        }
    if not s.get("nvidia_api_key"):
        raise AIError("No NVIDIA API key set. Add your key in Settings, or switch to local AI (Ollama).")
    return {
        "provider": "nvidia", "client": _client(NVIDIA_URL, s["nvidia_api_key"]),
        "embed_model": NVIDIA_EMBED_MODEL, "chat_model": NVIDIA_CHAT_MODEL,
        "batch": 128, "parallel": 3, "extra": True, "attempts": 6, "url": NVIDIA_URL,
        "vision_model": None if s.get("nvidia_vision", "on") == "off" else NVIDIA_VISION_MODELS[0],
        # Passwords, API keys and card numbers are replaced with placeholders before any text is sent.
        "redact": s.get("redact_secrets", "on") != "off",
    }


def sees_images(model: str) -> bool:
    """Whether an Ollama model reads images itself (see DocuMind's Models List)."""
    return models_list.sees_images(model)


def _ollama_vision_model(s: dict):
    """The image model for offline AI: None when off, the chat model itself for "same"."""
    choice = s.get("ollama_vision_model", "same") or "same"
    if choice == "off":
        return None
    if choice == "same":
        if sees_images(s["ollama_chat_model"]):
            return s["ollama_chat_model"]
        return "qwen3-vl:4b-thinking"   # a text-only chat model needs a separate one: DocuMind's default
    return choice


def redacting(settings=None) -> bool:
    """True when text sent to the AI has its secrets hidden (online AI with the setting on)."""
    try:
        return _config(settings)["redact"]
    except AIError:
        return False


def embed_model_id(settings=None) -> str:
    cfg = _config(settings)
    return f"{cfg['provider']}:{cfg['embed_model']}"


def _with_retry(call, what: str, cfg: dict, attempts=None):
    """Retry rate limits, timeouts and server errors with backoff. A refused connection to
    Ollama means the app isn't running, so it is reported straight away instead of retried."""
    attempts = attempts or cfg["attempts"]
    delay = 1.0
    for attempt in range(attempts):
        try:
            return call()
        except openai.APIConnectionError as e:
            if cfg["provider"] == "ollama":
                raise AIError(f"Can't reach Ollama at {cfg['url']}. Is the Ollama app running?") from e
            if attempt == attempts - 1:
                raise AIError("Can't reach NVIDIA's API. Check your internet connection.") from e
            time.sleep(delay)
            delay = min(delay * 2, 20)
        except (openai.RateLimitError, openai.APITimeoutError, openai.InternalServerError) as e:
            if attempt == attempts - 1:
                raise AIError(f"{what} failed after {attempts} tries: {e}") from e
            time.sleep(delay)
            delay = min(delay * 2, 20)
        except openai.AuthenticationError as e:
            raise AIError("The NVIDIA API key was rejected. Check it in Settings.") from e
        except openai.NotFoundError as e:
            raise AIError(f"Model not found ({e}). For Ollama, run `ollama pull <model>` first.") from e


def _prefix(cfg, texts, kind):
    # Ollama embedding models were trained with their own task prefixes (DocuMind's Models List);
    # models the user added take plain text.
    if cfg["provider"] != "ollama":
        return texts
    query, passage = models_list.prefixes(cfg["embed_model"])
    if not query and not passage and "nomic-embed" in cfg["embed_model"]:
        query, passage = "search_query: ", "search_document: "
    tag = query if kind == "query" else passage
    return [tag + t for t in texts] if tag else texts


def _ollama_embed(cfg, batch: list[str], attempts=None) -> list[list[float]]:
    """Ollama's own embed API: unlike its OpenAI-style one, it honours keep_alive."""
    body = {"model": cfg["embed_model"], "input": batch, "keep_alive": OLLAMA_KEEP_ALIVE, "truncate": True}
    _keep(cfg["embed_model"])
    tries = attempts or cfg["attempts"]
    for n in range(tries):
        try:
            r = httpx.post(f"{cfg['url']}/api/embed", json=body, timeout=600)
        except httpx.ConnectError as e:
            raise AIError(f"Can't reach Ollama at {cfg['url']}. Is the Ollama app running?") from e
        except httpx.TimeoutException as e:
            if n + 1 < tries:
                continue
            raise AIError("Ollama took too long to embed the text.") from e
        if r.status_code == 404:
            raise AIError(f"The embedding model {cfg['embed_model']} isn't downloaded in Ollama yet.")
        if r.status_code >= 400:
            if n + 1 < tries:
                time.sleep(1)
                continue
            raise AIError(f"Ollama couldn't embed the text: {r.text[:200]}")
        return r.json().get("embeddings") or []
    return []


def release_models(url: str = None):
    """DocuMind is quitting: unload every model it kept loaded in Ollama."""
    base = (url or load_settings().get("ollama_url") or "http://localhost:11434").rstrip("/")
    from . import ollama_setup
    ollama_setup.release_kept(base)


def _keep(model: str):
    """This request asks Ollama to keep `model` loaded forever: note it, so quitting unloads it."""
    if model and model not in _kept_here:
        _kept_here.add(model)
        from . import ollama_setup
        ollama_setup.remember_kept(model)


def embed(texts: list[str], kind: str = "passage", progress=None, settings=None, attempts=None) -> list[list[float]]:
    """Embed texts ("passage" for document chunks, "query" for questions)."""
    cfg = _config(settings)
    if cfg["redact"]:
        texts = [redact.redact(t) for t in texts]
    texts = _prefix(cfg, texts, kind)
    batches = [texts[i:i + cfg["batch"]] for i in range(0, len(texts), cfg["batch"])]
    results: list = [None] * len(batches)
    done = [0]
    lock = threading.Lock()

    def run(i):
        if cfg["provider"] == "ollama":
            results[i] = _ollama_embed(cfg, batches[i], attempts)
            with lock:
                done[0] += len(batches[i])
                if progress:
                    progress("embedding", done[0], len(texts))
            return
        kwargs = {"model": cfg["embed_model"], "input": batches[i], "encoding_format": "float"}
        if cfg["extra"]:
            kwargs["extra_body"] = {"input_type": kind, "modality": "text", "truncate": "END"}
        response = _with_retry(lambda: cfg["client"].embeddings.create(**kwargs), "Embedding", cfg, attempts)
        results[i] = [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
        with lock:
            done[0] += len(batches[i])
            if progress:
                progress("embedding", done[0], len(texts))

    if len(batches) <= 1:
        for i in range(len(batches)):
            run(i)
    else:
        with ThreadPoolExecutor(max_workers=cfg["parallel"]) as pool:
            list(pool.map(run, range(len(batches))))
    return [v for batch in results for v in batch]


_NO_THINK_SWITCH: set = set()   # Ollama models that reject "think" (e.g. Llama): don't send it again


# Ollama frees a model 5 minutes after its last request unless told otherwise, and each request
# resets that timer. While DocuMind runs, -1 keeps its models loaded until the user unloads them in
# Settings or DocuMind quits (it then unloads them; see release_models). Ollama's own default
# keep-alive is never changed, so models loaded outside DocuMind behave as usual.
OLLAMA_KEEP_ALIVE = -1
_kept_here: set = set()       # models this run already noted (saves rewriting the list on every answer)


def _post_chat(cfg, body: dict):
    """POST to Ollama's /api/chat with thinking off, leaving it out for models that don't support it."""
    body.setdefault("keep_alive", OLLAMA_KEEP_ALIVE)
    _keep(body["model"])
    if body["model"] in _NO_THINK_SWITCH:
        body.pop("think", None)
    response = httpx.post(f"{cfg['url']}/api/chat", json=body, timeout=600)
    if response.status_code == 400 and "think" in response.text.lower() and "think" in body:
        _NO_THINK_SWITCH.add(body["model"])
        body.pop("think")
        response = httpx.post(f"{cfg['url']}/api/chat", json=body, timeout=600)
    return response


def _ollama_chat(cfg, system_prompt: str, user_prompt: str, think: bool = False) -> str:
    """Ollama's own chat API, so the context window (num_ctx) can be set on every request.
    Its OpenAI-compatible API can't, and Ollama's small default window silently cuts the
    document excerpts out of long prompts. Everything stays on this computer (localhost)."""
    body = {
        "model": cfg["chat_model"],
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "stream": False,
        "think": bool(think),   # reason first only when asked (DocuMind's Thinking setting)
        "options": {"temperature": 0.1, "num_ctx": cfg["context"], "num_predict": 2048 + (think_room() if think else 0)},
    }
    try:
        response = _post_chat(cfg, body)
    except httpx.ConnectError as e:
        raise AIError(f"Can't reach Ollama at {cfg['url']}. Is the Ollama app running?") from e
    except httpx.TimeoutException as e:
        raise AIError("Ollama took more than 10 minutes to answer. Try a smaller model or the 16K context window in Settings.") from e
    if response.status_code == 404:
        raise AIError(f"Model {cfg['chat_model']} isn't installed. Run: ollama pull {cfg['chat_model']}")
    if response.status_code >= 400:
        detail = response.text[:300]
        if "memory" in detail.lower():
            raise AIError("Not enough memory for this model and context window. Choose Qwen 3.5 4B or the 16K window in Settings.")
        raise AIError(f"Ollama error {response.status_code}: {detail}")
    return _THINK.sub("", response.json().get("message", {}).get("content", "") or "").strip()


def _ollama_error(cfg, status: int, detail: str) -> "AIError":
    if status == 404:
        return AIError(f"Model {cfg['chat_model']} isn't installed. Run: ollama pull {cfg['chat_model']}")
    if "memory" in detail.lower():
        return AIError("Not enough memory for this model and context window. Choose Qwen 3.5 4B or the 16K window in Settings.")
    return AIError(f"Ollama error {status}: {detail[:300]}")


def _ollama_stream(cfg, system_prompt: str, user_prompt: str, think: bool = False):
    """Ollama's chat API with stream on: yields the answer's text piece by piece as it is written.
    With think on, the model's reasoning comes first, as Thought pieces. If the reasoning uses up all
    its room before the answer starts, the answer is asked for once more with twice the room."""
    body = {
        "model": cfg["chat_model"],
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "stream": True, "think": bool(think), "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {"temperature": 0.1, "num_ctx": cfg["context"], "num_predict": 2048 + (think_room() if think else 0)},
    }
    _keep(body["model"])
    if body["model"] in _NO_THINK_SWITCH:
        body.pop("think", None)
    seen = {"answer": False, "thought": False}
    for piece in _ollama_stream_once(cfg, body, seen):
        yield piece
    if think and seen["thought"] and not seen["answer"]:
        body["options"]["num_predict"] = min(body["options"]["num_predict"] * 2, cfg["context"])
        for piece in _ollama_stream_once(cfg, body, seen):
            yield piece


def _ollama_stream_once(cfg, body, seen):
    for attempt in range(2):
        try:
            with httpx.stream("POST", f"{cfg['url']}/api/chat", json=body, timeout=httpx.Timeout(600, connect=10)) as r:
                if r.status_code >= 400:
                    detail = r.read().decode("utf-8", "replace")
                    if r.status_code == 400 and "think" in detail.lower() and "think" in body and attempt == 0:
                        _NO_THINK_SWITCH.add(body["model"])
                        body.pop("think")
                        continue
                    raise _ollama_error(cfg, r.status_code, detail)
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        part = json.loads(line)
                    except ValueError:
                        continue
                    if part.get("error"):
                        raise _ollama_error(cfg, 500, str(part["error"]))
                    message = part.get("message") or {}
                    if message.get("thinking"):
                        seen["thought"] = True
                        yield Thought(message["thinking"])
                    piece = message.get("content") or ""
                    if piece:
                        if piece.strip():
                            seen["answer"] = True
                        yield piece
                    if part.get("done"):
                        return
                return
        except httpx.ConnectError as e:
            raise AIError(f"Can't reach Ollama at {cfg['url']}. Is the Ollama app running?") from e
        except httpx.TimeoutException as e:
            raise AIError("Ollama took more than 10 minutes to answer. Try a smaller model or the 16K context window in Settings.") from e


def chat_stream(system_prompt: str, user_prompt: str, settings=None, think: bool = False):
    """Like chat(), but the answer arrives piece by piece. Returns (pieces, redactor): pieces is an
    iterator of text (reasoning, if any, as Thought pieces first); redactor (online AI only, else None)
    restores hidden secrets in the answer."""
    cfg = _config(settings)
    if cfg["provider"] == "ollama":
        return _ollama_stream(cfg, system_prompt, user_prompt, think), None
    hider = redact.Redactor() if cfg["redact"] else None
    if hider:
        system_prompt, user_prompt = hider.redact(system_prompt), hider.redact(user_prompt)

    # Online AI works on its own: Nemotron decides whether to reason (NVIDIA's default), with room
    # for its reasoning and the answer. There is no Thinking setting for online AI.
    room = {"max": 2048 + NVIDIA_ANSWER_REASONING}

    def create():
        return cfg["client"].chat.completions.create(
            model=cfg["chat_model"],
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.1, max_tokens=room["max"], stream=True)

    def one_pass(seen):
        stream = _with_retry(create, "Answering", cfg)
        for chunk in stream:
            if not (chunk.choices and chunk.choices[0].delta):
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None) or (getattr(delta, "model_extra", None) or {}).get("reasoning_content")
            if reasoning:
                seen["thought"] = True
                yield Thought(reasoning)
            if delta.content:
                if _THINK.sub("", delta.content).strip():
                    seen["answer"] = True
                yield delta.content

    def pieces():
        seen = {"answer": False, "thought": False}
        yield from one_pass(seen)
        if seen["thought"] and not seen["answer"]:      # the reasoning used up all the room
            room["max"] *= 2
            yield from one_pass(seen)
    return pieces(), hider


class Answer(str):
    """An answer from online AI, still with placeholders for hidden secrets. .redactor turns
    them back into masked or real values on this computer (see redact.Redactor.restore)."""
    redactor = None


def _answer(text: str, redactor) -> str:
    out = Answer(text or "")
    out.redactor = redactor
    return out


def chat(system_prompt: str, user_prompt: str, settings=None, think: bool = False) -> str:
    cfg = _config(settings)
    if cfg["provider"] == "ollama":
        return _ollama_chat(cfg, system_prompt, user_prompt, think)
    hider = redact.Redactor() if cfg["redact"] else None
    if hider:
        system_prompt, user_prompt = hider.redact(system_prompt), hider.redact(user_prompt)
    def ask(max_tokens):
        return _with_retry(lambda: cfg["client"].chat.completions.create(
            model=cfg["chat_model"],
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.1, max_tokens=max_tokens), "Answering", cfg)
    completion = ask(2048)
    text = _THINK.sub("", completion.choices[0].message.content or "").strip()
    if not text and completion.choices[0].finish_reason == "length":
        # A reasoning model used the whole budget thinking: ask again with room for the answer.
        completion = ask(2048 + NVIDIA_REASONING_ROOM)
        text = _THINK.sub("", completion.choices[0].message.content or "").strip()
    if not text:
        raise AIError("NVIDIA returned an empty answer. Try asking again.")
    return _answer(text, hider)


# ---------------------------------------------------------------------------
# Image model (Ollama only): photos without text
# ---------------------------------------------------------------------------
# The LLM, the image model and the embedding model stay in memory together while DocuMind runs
# (keep_alive -1 on every request; see OLLAMA_KEEP_ALIVE). Requests to the image model are made
# one at a time, so indexing several photos never loads it twice.
# tokens: up to 3 photos (~800 each) + question + excerpts. 8 GB computers: 1 photo and a 4K window,
# so the image model fits in the memory left next to the system (about 4.4 GB).
VISION_CONTEXT = 8192      # default window of a separate vision model (Settings: 8K, 16K, 32K)


def vision_context(settings=None) -> int:
    s = settings or appdata.load_settings()
    try:
        return int(s.get("ollama_vision_context") or VISION_CONTEXT)
    except (TypeError, ValueError):
        return VISION_CONTEXT


def _room_for_window(wanted: int, window: int) -> int:
    for room in (16384, 8192, 4096):
        if room <= wanted and window >= DEPTH_MIN_WINDOW[room]:
            return room
    return THINK_ROOM
_vision_lock = threading.Lock()

# Approximate memory use (GB): 4-bit weights, cache per 1K tokens of context.
_MODEL_MEMORY = {
    "llama3.2:3b": (2.0, 0.11), "llama3.1:8b": (4.9, 0.125),
    "qwen3-vl:4b": (3.3, 0.14), "qwen3-vl:8b": (6.1, 0.14), "qwen3-vl:4b-thinking": (3.3, 0.14),
    # Qwen 3.5 keeps a full cache in only some of its layers, so long windows cost less memory
    "qwen3.5:4b": (3.4, 0.05), "qwen3.5:9b": (6.6, 0.07),
}
SYSTEM_RESERVE_GB = 3.5        # the operating system, DocuMind and a browser


def model_memory_gb(model: str, context: int) -> float:
    m = models_list.find(model)
    if m and m.get("weights_gb"):
        weights, per_1k = m["weights_gb"], m.get("cache_per_1k_gb", 0.13)
    else:
        weights, per_1k = _MODEL_MEMORY.get(model, (6.0, 0.13))
    return weights + per_1k * context / 1024 + 0.5


def _fits_together(a: str, a_ctx: int, b: str, b_ctx: int) -> bool:
    ram = appdata.RAM_GB
    if ram <= 0:
        return True  # unknown computer: leave it to Ollama
    return model_memory_gb(a, a_ctx) + model_memory_gb(b, b_ctx) <= ram - SYSTEM_RESERVE_GB


def _unload(cfg, model: str):
    """Ask Ollama to free a model's memory now. Harmless if it isn't loaded or installed."""
    try:
        httpx.post(f"{cfg['url']}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
    except httpx.HTTPError:
        pass


def _make_room(cfg, using: str, using_ctx: int, other: str, other_ctx: int):
    if other and other != using and not _fits_together(using, using_ctx, other, other_ctx):
        _unload(cfg, other)


def vision_model(settings=None):
    """The image model to use, or None when image analysis is turned off."""
    try:
        cfg = _config(settings)
    except AIError:
        return None
    return cfg.get("vision_model")


def _nvidia_vision(cfg, messages, num_predict: int, think: bool = False) -> str:
    """NVIDIA's OpenAI-compatible API with images as data URLs. Falls back to the next model
    when one has been retired (404). Text is sent with secrets hidden (pictures can't be)."""
    hider = redact.Redactor() if cfg["redact"] else None
    parts = []
    for m in messages:
        content = hider.redact(m["content"]) if hider else m["content"]
        if m.get("images"):
            content = [{"type": "text", "text": content}] + [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}} for b64 in m["images"]]
        parts.append({"role": m["role"], "content": content})
    order = nvidia_vision_candidates(cfg)
    last = None
    for model in order:
        # Nemotron models reason step by step before answering. DocuMind asks for no (or low)
        # reasoning, but NVIDIA's hosted endpoint may ignore that (seen in Nov 2026), and reasoning
        # tokens count toward max_tokens. So reasoning models get room for both, and an empty
        # answer moves on to the next model instead of storing an empty description.
        reasoning = "nemotron" in model
        extra = ({"chat_template_kwargs": {"enable_thinking": bool(think)}, "reasoning_effort": "medium" if think else "low"}
                 if reasoning else None)
        budget = num_predict + (NVIDIA_REASONING_ROOM if reasoning else 0) + (think_room() if think else 0)

        def call(extra=extra, model=model, budget=budget):
            return cfg["client"].chat.completions.create(
                model=model, messages=parts, temperature=0.1, max_tokens=budget,
                **({"extra_body": extra} if extra else {}))
        try:
            try:
                response = _with_retry(call, "Image analysis", cfg)
            except openai.BadRequestError as e:
                if not extra:
                    raise
                response = _with_retry(lambda: call(extra=None), "Image analysis", cfg)  # option not supported
        except AIError as e:
            if isinstance(e.__cause__, openai.NotFoundError):
                last = e
                _nvidia_catalog["ids"] = None  # the list was out of date: read it again next time
                continue
            raise
        except openai.BadRequestError as e:
            raise AIError(f"NVIDIA couldn't read the image ({model}): {e}") from e
        text = _THINK.sub("", response.choices[0].message.content or "").strip()
        if not text:
            last = AIError(f"{model} returned only its reasoning, no answer")
            continue  # e.g. the reasoning used up the token budget: try the next model
        _nvidia_vision_ok["model"] = model
        return _answer(text, hider)
    raise AIError("None of NVIDIA's image models is available right now. Try again later, or switch "
                  "to offline AI in Settings.") from last


def _vision(cfg, messages, num_predict: int, think: bool = False) -> str:
    if cfg["provider"] == "nvidia":
        return _nvidia_vision(cfg, messages, num_predict, think)
    return _ollama_vision(cfg, messages, num_predict, think)


def _always_thinks(model: str) -> bool:
    """Thinking-only versions (e.g. qwen3-vl:4b-thinking) reason even when asked not to."""
    return "thinking" in (model or "").lower()


def _ollama_vision(cfg, messages, num_predict: int, think: bool = False) -> str:
    model = cfg["vision_model"]
    same = model == cfg["chat_model"]
    reasons = think or _always_thinks(model)
    # When the chat model reads the photos itself, use its own window and keep-alive: a different
    # window would make Ollama load the model a second time.
    body = {"model": model, "messages": messages, "stream": False, "think": bool(think),
            "options": {"temperature": 0.1, "num_ctx": cfg["context"] if same else vision_context(),
                        "num_predict": num_predict + ((think_room() if same else _room_for_window(think_room(), vision_context())) if think
                                                      else (THINK_ROOM if reasons else 0))}}
    with _vision_lock:
        try:
            response = _post_chat(cfg, body)
        except httpx.ConnectError as e:
            raise AIError(f"Can't reach Ollama at {cfg['url']}. Is the Ollama app running?") from e
        except httpx.TimeoutException as e:
            raise AIError("The image model took more than 10 minutes. Try a smaller model in Settings.") from e
    if response.status_code == 404:
        raise AIError(f"Image model {model} isn't installed. Run: ollama pull {model}")
    if response.status_code >= 400:
        detail = response.text[:300]
        if "memory" in detail.lower():
            raise AIError("Not enough memory for the image model. Choose a smaller model in Settings and close other apps.")
        raise AIError(f"Ollama error {response.status_code}: {detail}")
    message = response.json().get("message", {}) or {}
    text = _THINK.sub("", message.get("content") or "").strip()
    if not text and (message.get("thinking") or "<think>" in (message.get("content") or "")):
        # The reasoning used up the whole budget before the answer: once more, with twice the room.
        body["options"]["num_predict"] *= 2
        with _vision_lock:
            response = _post_chat(cfg, body)
        if response.status_code < 400:
            message = response.json().get("message", {}) or {}
            text = _THINK.sub("", message.get("content") or "").strip()
    return text


DESCRIBE_PROMPT = """Describe this image so that someone can later find it and ask questions about it without seeing it.
Write plain sentences, no markdown, no lists of bullet symbols. Cover, where they apply:
what the image shows overall (product photo, chart, diagram, scene, screenshot, document photo);
each main object or product: what it is, as specifically as you can tell (for example "a cordless drill", "a USB-C charger"), then its colour, material, shape, size cues, parts and features;
for a recognisable product, one sentence on what it is typically used for, starting "Typically used for";
brand names, labels, numbers or any other text that is visible, copied exactly;
condition: new, worn, damaged, broken, dirty, and where;
how many of each thing there are;
for charts and diagrams: the title, axes, values, trends and what the diagram explains;
the setting and background.
Only describe what is actually visible. Do not guess prices, exact model numbers or anything you cannot see."""


def describe_image(jpeg: bytes, filename: str, settings=None) -> str:
    """One description per photo, written when it is uploaded; it is embedded and searched like text."""
    cfg = _config(settings)
    if not cfg.get("vision_model"):
        raise AIError("Image analysis is turned off. Turn it on in Settings.")
    messages = [{"role": "user", "content": f"File name: {filename}\n\n{DESCRIBE_PROMPT}",
                 "images": [base64.b64encode(jpeg).decode()]}]
    text = _vision(cfg, messages, num_predict=600)
    if getattr(text, "redactor", None):
        text = text.redactor.restore(text, "full")  # stored on this computer only
    if not text:
        raise AIError("The image model returned an empty description. Try again.")
    return text


CHART_PROMPT = """This picture is from {where}. It is probably a chart or a table (for example a screenshot pasted into a slide).
Read its data so that someone can answer questions about it without seeing it. Write plain text, no markdown:
Line 1: the kind of chart or table and its title.
Line 2: axis titles and units, if shown.
Then a table, one row per category or x value, one column per series, columns separated by " | ", with a header row.
Use the exact numbers printed in data labels or cells. If a value has no label, estimate it from the gridlines and write ~ before it.
Last line: the main trend or takeaway in one sentence.
If it is not a chart or a table, describe what it shows and copy any visible text exactly."""


def read_picture(jpeg: bytes, filename: str, where: str, kind: str = "chart", settings=None) -> str:
    """A picture inside a document: read a chart/table's data, or describe a photo."""
    cfg = _config(settings)
    if not cfg.get("vision_model"):
        raise AIError("Image analysis is turned off. Turn it on in Settings.")
    prompt = CHART_PROMPT.format(where=f"{filename}, {where}") if kind == "chart" else f"File: {filename}, {where}\n\n{DESCRIBE_PROMPT}"
    messages = [{"role": "user", "content": prompt, "images": [base64.b64encode(jpeg).decode()]}]
    text = _vision(cfg, messages, num_predict=900)
    return text.redactor.restore(text, "full") if getattr(text, "redactor", None) else text


def answer_with_images(system_prompt: str, user_prompt: str, images: list, settings=None, think: bool = False) -> str:
    """Answer a question that is about photos: the image model looks at them again (up to 3),
    together with the text excerpts. Used instead of the chat model, so one model runs at a time."""
    cfg = _config(settings)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt,
                 "images": [base64.b64encode(data).decode() for _, data in images]}]
    return _vision(cfg, messages, num_predict=1500, think=think)


def test_connection(settings: dict) -> dict:
    """Check the chosen provider. For Ollama, also report which of the three models are downloaded,
    so Settings can show a setup checklist with the exact commands."""
    try:
        cfg = _config(settings)
    except AIError as e:
        return {"ok": False, "message": str(e), "code": "no_key"}
    if cfg["provider"] == "ollama":
        try:
            names = [m.id for m in cfg["client"].models.list().data]
        except Exception:
            return {"ok": False, "provider": "ollama", "code": "ollama_unreachable",
                    "message": f"Ollama isn't running at {cfg['url']}. Install it from ollama.com and open the Ollama app."}
        have = lambda m: any(n == m or n.startswith(m + ":") or (":" not in m and n.split(":")[0] == m) for n in names)
        models = [{"role": "Search (embeddings)", "model": cfg["embed_model"], "installed": have(cfg["embed_model"])},
                  {"role": "Answers and images" if cfg.get("vision_model") == cfg["chat_model"] else "Answers",
                   "model": cfg["chat_model"], "installed": have(cfg["chat_model"])}]
        if cfg.get("vision_model") and cfg["vision_model"] != cfg["chat_model"]:
            models.append({"role": "Image analysis", "model": cfg["vision_model"], "installed": have(cfg["vision_model"])})
        missing = [m["model"] for m in models if not m["installed"]]
        info = {"ok": not missing, "provider": "ollama", "models": models, "missing": missing,
                "embed_model": cfg["embed_model"], "chat_model": cfg["chat_model"],
                "vision_model": cfg.get("vision_model"), "vision_ready": have(cfg["vision_model"]) if cfg.get("vision_model") else None}
        if missing:
            info["code"] = "models_missing"
            info["message"] = "Download the missing models: " + "  ".join(f"ollama pull {m}" for m in missing)
            # Without the search and answer models nothing works; a missing image model only affects photos.
            info["ok"] = all(m["installed"] for m in models if m["role"] != "Image analysis")
        if have(cfg["embed_model"]):
            try:
                info["dimensions"] = len(embed(["DocuMind connection test"], kind="query", settings=settings, attempts=1)[0])
            except AIError as e:
                return {**info, "ok": False, "message": str(e)}
        return info
    try:
        vec = embed(["DocuMind connection test"], kind="query", settings=settings, attempts=1)[0]
    except AIError as e:
        code = "bad_key" if "rejected" in str(e) else "unreachable"
        return {"ok": False, "provider": "nvidia", "code": code, "message": str(e)}
    except Exception as e:
        return {"ok": False, "provider": "nvidia", "code": "unreachable", "message": f"{type(e).__name__}: {e}"}
    vision = None
    if cfg.get("vision_model"):
        candidates = nvidia_vision_candidates(cfg, fresh=True)  # "Test" always reads the current list
        vision = candidates[0] if candidates else None
    return {"ok": True, "provider": "nvidia", "embed_model": cfg["embed_model"], "chat_model": cfg["chat_model"],
            "vision_model": vision or cfg.get("vision_model"),
            "vision_ready": (vision is not None) if cfg.get("vision_model") else None,
            "dimensions": len(vec)}
