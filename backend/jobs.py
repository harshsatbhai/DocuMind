"""Background indexing.

POST /upload only reads the files and returns job ids straight away; the work (parse -> embed ->
save) runs here, and the UI polls GET /jobs for real progress ("OCR page 212 of 500").
Two files are indexed at a time; within a file, OCR and embedding are already parallel.
"""
import hashlib
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import ai, storage
from . import privacy, redact

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="index")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")

STAGE_LABELS = {
    "queued": "Waiting",
    "reading": "Reading page {done} of {total}",
    "ocr": "OCR page {done} of {total}",
    "parsing": "Extracting text",
    "describing": "Reading pictures with the local image model ({done} of {total})",
    "pictures": "Reading text in pictures ({done} of {total})",
    "embedding": "Embedding {done} of {total} chunks",
    "saving": "Saving",
    "reused": "Already indexed, reusing",
    "done": "Done",
    "failed": "Failed",
}


def _update(job_id, **fields):
    with _lock:
        job = _jobs[job_id]
        job.update(fields)
        label = STAGE_LABELS.get(job["stage"], job["stage"])
        job["label"] = label.format(done=job.get("done", 0), total=job.get("total", 0))


def submit(session_id: str, filename: str, data: bytes) -> dict:
    job_id = str(uuid.uuid4())
    with _lock:
        _jobs[job_id] = {"job_id": job_id, "session_id": session_id, "filename": filename,
                         "status": "running", "stage": "queued", "label": "Waiting", "done": 0, "total": 0,
                         "doc": None, "error": None, "started": time.time()}
    _pool.submit(_run, job_id, session_id, filename, data)
    return dict(_jobs[job_id])


def get(session_id: str, job_ids=None) -> list[dict]:
    with _lock:
        jobs = [dict(j) for j in _jobs.values() if j["session_id"] == session_id
                and (not job_ids or j["job_id"] in job_ids)]
        # forget finished jobs after 10 minutes
        cutoff = time.time() - 600
        for jid in [k for k, j in _jobs.items() if j["status"] != "running" and j["started"] < cutoff]:
            del _jobs[jid]
    return jobs


# Spreadsheets now come with exact, computed figures: files indexed before that are read again.
SHEET_EXTS = (".xlsx", ".csv", ".tsv")
SHEETS_VERSION = ":sheets2"


def _run(job_id, session_id, filename, data):
    # The document reader loads large libraries (pandas, docx, pptx...); it is imported on first use
    # (or by warm_up() shortly after start) so the engine is ready sooner.
    from .parser import NoTextInImage, parse_file_to_chunks
    doc_id = str(uuid.uuid4())
    try:
        sha = hashlib.sha256(data).hexdigest()
        if filename.lower().endswith(SHEET_EXTS):
            sha += SHEETS_VERSION        # spreadsheets read by an older version are read again
        model = ai.embed_model_id()
        reused = storage.copy_cached_document(sha, model, session_id, doc_id, filename, size_bytes=len(data))
        if reused is not None:
            _update(job_id, stage="reused")
            chunks_count = reused
        else:
            _update(job_id, stage="parsing")
            try:
                chunks = parse_file_to_chunks(
                    data, filename, progress=lambda stage, done, total: _update(job_id, stage=stage, done=done, total=total),
                    describe=_picture_reader(filename))
            except NoTextInImage as e:
                chunks = _describe_photo(job_id, filename, data, sha, e)
            _update(job_id, stage="embedding", done=0, total=len(chunks))
            embeddings = ai.embed(chunks, kind="passage",
                                  progress=lambda stage, done, total: _update(job_id, stage=stage, done=done, total=total))
            _update(job_id, stage="saving")
            storage.insert_document(session_id, doc_id, filename, sha, model, chunks, embeddings, size_bytes=len(data))
            chunks_count = len(chunks)
            hidden = redact.count("\n".join(chunks)) if ai.redacting() else 0
        try:
            storage.save_original(doc_id, filename, data)   # for "View file"
        except OSError as e:
            print(f"Could not keep a copy of {filename} for viewing: {e}")
        _update(job_id, status="done", stage="done",
                doc={"doc_id": doc_id, "filename": filename, "chunks_count": chunks_count,
                     "size_bytes": len(data), "created_at": time.time(),
                     "secrets_hidden": hidden if reused is None else 0})
    except Exception as e:
        message = privacy.hide_paths(str(e))     # e.g. a temporary file's path
        if filename.lower().endswith(IMAGE_EXTS) and "Could not extract any text" in message:
            message = "No readable text found."
        print(f"Failed to process {filename}: {e}")
        _update(job_id, status="failed", stage="failed", error=message)


def _picture_reader(filename):
    """The image model as a callback for pictures inside documents, or None when it's off."""
    if not ai.vision_model():
        return None
    return lambda jpeg, kind, where: ai.read_picture(jpeg, filename, where, kind)


def _describe_photo(job_id, filename, data, sha, reason) -> list[str]:
    from .parser import _header, image_for_vision
    """A photo without text (or no Tesseract): the local image model describes it once, and the
    description is indexed like text. A resized copy is kept for questions about the photo."""
    if not ai.vision_model():
        if reason.text.strip():
            # A few words only (a one-word sign, a label): index them, as before image analysis existed.
            return [_header(filename, "OCR text from image") + "\n" + reason.text.strip()]
        if reason.ocr_missing:
            raise ValueError(str(reason))
        raise ValueError("No readable text found. To analyze photos without text, turn on image analysis in Settings.")
    _update(job_id, stage="describing", done=1, total=1)
    jpeg = image_for_vision(data)
    description = ai.describe_image(jpeg, filename)
    storage.save_image(sha, jpeg)
    return [_header(filename, "image description") + "\n" + description]


def any_running() -> bool:
    with _lock:
        return any(j["status"] == "running" for j in _jobs.values())


def warm_up():
    """Load the document reader in the background after start, so the first upload doesn't wait for it."""
    import importlib
    threading.Thread(target=importlib.import_module, args=(".parser", __package__), daemon=True).start()
