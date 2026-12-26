"""SQLite storage for the DocuMind desktop app.

One file, documind.db, in the app-data folder: documents, chunks (with embeddings), chat messages.
Nothing to install: SQLite ships with Python.

Embeddings are stored L2-normalised as float32 BLOBs, so cosine similarity is a dot product.
Search is exact (brute force) with numpy, streamed in batches so memory stays small; on a laptop
this is well under a second for tens of thousands of chunks.
Each document records which embedding model made its vectors (e.g. "nvidia:nvidia/nemotron-3.5-embed-1b"
or "ollama:nomic-embed-text"), so switching AI provider never mixes incompatible vectors.
"""
import os
import shutil
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager



class _LazyNumpy:
    """numpy loads on first use (search, saving vectors), not at engine start."""
    def __getattr__(self, name):
        import numpy
        globals()["np"] = numpy
        return getattr(numpy, name)


np = _LazyNumpy()

from .appdata import data_dir, images_dir

_local = threading.local()
_write_lock = threading.Lock()
SEARCH_BATCH = 4096


def _db_path():
    return str(data_dir() / "documind.db")


def _conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(_db_path(), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn = conn
    return conn


@contextmanager
def _write():
    with _write_lock:
        conn = _conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def init_db():
    with _write() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id       TEXT PRIMARY KEY,
            session_id   TEXT NOT NULL,
            filename     TEXT NOT NULL,
            sha256       TEXT NOT NULL,
            embed_model  TEXT NOT NULL,
            dim          INTEGER NOT NULL,
            chunks_count INTEGER NOT NULL,
            created_at   REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS documents_session ON documents(session_id);
        CREATE INDEX IF NOT EXISTS documents_hash ON documents(sha256, embed_model);
        CREATE TABLE IF NOT EXISTS chunks (
            id        INTEGER PRIMARY KEY,
            doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            idx       INTEGER NOT NULL,
            content   TEXT NOT NULL,
            embedding BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY,
            session_id TEXT NOT NULL,
            role       TEXT NOT NULL,
            content    TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id);
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS chats (
            chat_id    TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            title      TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS chats_session ON chats(session_id);
        """)
        # Several chats share one set of documents. Messages saved before chats existed
        # are moved into one chat per workspace, titled with its first question.
        # File size, shown in the documents table (0 for documents indexed before it was stored).
        if "size_bytes" not in [r[1] for r in c.execute("PRAGMA table_info(documents)")]:
            c.execute("ALTER TABLE documents ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0")
        c.execute("CREATE TABLE IF NOT EXISTS notes_cache (key TEXT PRIMARY KEY, notes TEXT NOT NULL, created_at REAL NOT NULL)")
        _init_keyword_index(c)
        if "pinned" not in [r[1] for r in c.execute("PRAGMA table_info(chats)")]:
            c.execute("ALTER TABLE chats ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
        cols = [r[1] for r in c.execute("PRAGMA table_info(messages)")]
        if "chat_id" not in cols:
            c.execute("ALTER TABLE messages ADD COLUMN chat_id TEXT")
        c.execute("CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id)")
        for row in c.execute("SELECT session_id, MIN(created_at) AS t FROM messages "
                             "WHERE chat_id IS NULL GROUP BY session_id").fetchall():
            first = c.execute("SELECT content FROM messages WHERE session_id=? AND chat_id IS NULL AND role='user' "
                              "ORDER BY created_at, id LIMIT 1", (row["session_id"],)).fetchone()
            chat_id = str(uuid.uuid4())
            c.execute("INSERT INTO chats (chat_id, session_id, title, created_at) VALUES (?,?,?,?)",
                      (chat_id, row["session_id"], chat_title(first[0] if first else ""), row["t"]))
            c.execute("UPDATE messages SET chat_id=? WHERE session_id=? AND chat_id IS NULL", (chat_id, row["session_id"]))


def _normalise(vectors) -> "np.ndarray":
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


# ---------------------------------------------------------------- documents
_DOC_COLS = "(doc_id, session_id, filename, sha256, embed_model, dim, chunks_count, created_at, size_bytes)"


def insert_document(session_id, doc_id, filename, sha256, embed_model, chunks, embeddings, size_bytes=0):
    vecs = _normalise(embeddings)
    with _write() as c:
        c.execute(f"INSERT INTO documents {_DOC_COLS} VALUES (?,?,?,?,?,?,?,?,?)",
                  (doc_id, session_id, filename, sha256, embed_model, vecs.shape[1], len(chunks), time.time(), size_bytes))
        c.executemany("INSERT INTO chunks (doc_id, idx, content, embedding) VALUES (?,?,?,?)",
                      [(doc_id, i, text, vecs[i].tobytes()) for i, text in enumerate(chunks)])
        c.execute("INSERT OR REPLACE INTO meta VALUES ('last_session', ?)", (session_id,))


def copy_cached_document(sha256, embed_model, session_id, doc_id, filename, size_bytes=0):
    """Same file already indexed with the same model (any session)? Copy its chunks: no re-parsing,
    no re-embedding. Returns the chunk count, or None when there is nothing to reuse."""
    c = _conn()
    src = c.execute("SELECT doc_id, dim FROM documents WHERE sha256=? AND embed_model=? LIMIT 1",
                    (sha256, embed_model)).fetchone()
    if src is None:
        return None
    with _write() as w:
        n = w.execute("SELECT COUNT(*) FROM chunks WHERE doc_id=?", (src["doc_id"],)).fetchone()[0]
        w.execute(f"INSERT INTO documents {_DOC_COLS} VALUES (?,?,?,?,?,?,?,?,?)",
                  (doc_id, session_id, filename, sha256, embed_model, src["dim"], n, time.time(), size_bytes))
        w.execute("INSERT INTO chunks (doc_id, idx, content, embedding) "
                  "SELECT ?, idx, content, embedding FROM chunks WHERE doc_id=? ORDER BY idx",
                  (doc_id, src["doc_id"]))
        w.execute("INSERT OR REPLACE INTO meta VALUES ('last_session', ?)", (session_id,))
    return n


def list_documents(session_id):
    rows = _conn().execute("SELECT doc_id, filename, chunks_count, embed_model, size_bytes, created_at FROM documents "
                           "WHERE session_id=? ORDER BY created_at", (session_id,)).fetchall()
    return [dict(r) for r in rows]


def documents_with_other_model(doc_ids, embed_model):
    if not doc_ids:
        return []
    q = ",".join("?" * len(doc_ids))
    rows = _conn().execute(f"SELECT doc_id, filename FROM documents WHERE doc_id IN ({q}) AND embed_model != ?",
                           (*doc_ids, embed_model)).fetchall()
    return [dict(r) for r in rows]


def chunk_texts(doc_id):
    return [r[0] for r in _conn().execute("SELECT content FROM chunks WHERE doc_id=? ORDER BY idx", (doc_id,))]


def replace_embeddings(doc_id, embed_model, embeddings):
    """Re-embed a document's stored chunks with another model (after the user switches provider)."""
    vecs = _normalise(embeddings)
    with _write() as c:
        ids = [r[0] for r in c.execute("SELECT id FROM chunks WHERE doc_id=? ORDER BY idx", (doc_id,))]
        c.executemany("UPDATE chunks SET embedding=? WHERE id=?", [(vecs[i].tobytes(), ids[i]) for i in range(len(ids))])
        c.execute("UPDATE documents SET embed_model=?, dim=? WHERE doc_id=?", (embed_model, vecs.shape[1], doc_id))


def delete_document(session_id, doc_id):
    with _write() as c:
        c.execute("DELETE FROM documents WHERE session_id=? AND doc_id=?", (session_id, doc_id))
        c.execute("DELETE FROM notes_cache WHERE key LIKE ?", (doc_id + ":%",))   # notes quote the document
    prune_images()
    prune_files()


# ---- original files, for the file viewer. Named by doc_id; removed with their document.
def files_dir():
    path = data_dir() / "files"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_original(doc_id, filename, data: bytes):
    ext = "".join(ch for ch in os.path.splitext(filename)[1].lower() if ch.isalnum() or ch == ".")[:10]
    path = files_dir() / f"{doc_id}{ext}"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def load_original(doc_id):
    for path in files_dir().glob(f"{doc_id}*"):
        if path.name.endswith(".tmp"):
            continue
        return path.read_bytes()
    return None


def prune_files():
    keep = {r[0] for r in _conn().execute("SELECT doc_id FROM documents")}
    for path in files_dir().iterdir():
        if path.name.split(".", 1)[0] not in keep:
            try:
                path.unlink()
            except OSError:
                pass


def get_document(session_id, doc_id):
    row = _conn().execute("SELECT doc_id, filename, chunks_count, size_bytes, created_at FROM documents "
                          "WHERE session_id=? AND doc_id=?", (session_id, doc_id)).fetchone()
    return dict(row) if row else None


def rename_document(session_id, doc_id, new_name):
    """Rename a document. Its excerpts start with "[Source: name ...]", which answers quote, so those change too."""
    with _write() as c:
        row = c.execute("SELECT filename FROM documents WHERE session_id=? AND doc_id=?", (session_id, doc_id)).fetchone()
        if not row:
            return False
        old = row[0]
        c.execute("UPDATE documents SET filename=? WHERE doc_id=?", (new_name, doc_id))
        prefix = f"[Source: {old}"
        c.execute("UPDATE chunks SET content = ? || substr(content, ?) WHERE doc_id=? AND substr(content, 1, ?) = ?",
                  (f"[Source: {new_name}", len(prefix) + 1, doc_id, len(prefix), prefix))
    return True


def document_chunks(session_id, doc_id):
    rows = _conn().execute("SELECT c.idx, c.content FROM chunks c JOIN documents d ON d.doc_id=c.doc_id "
                           "WHERE d.session_id=? AND d.doc_id=? ORDER BY c.idx", (session_id, doc_id)).fetchall()
    return [(r[0], r[1]) for r in rows]


def pin_chat(session_id, chat_id, pinned: bool):
    with _write() as c:
        c.execute("UPDATE chats SET pinned=? WHERE session_id=? AND chat_id=?", (1 if pinned else 0, session_id, chat_id))


def rename_chat(session_id, chat_id, title):
    with _write() as c:
        c.execute("UPDATE chats SET title=? WHERE session_id=? AND chat_id=?", (title, session_id, chat_id))


def clear_session(session_id):
    with _write() as c:
        for (doc_id,) in c.execute("SELECT doc_id FROM documents WHERE session_id=?", (session_id,)).fetchall():
            c.execute("DELETE FROM notes_cache WHERE key LIKE ?", (doc_id + ":%",))
        c.execute("DELETE FROM documents WHERE session_id=?", (session_id,))
        c.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        c.execute("DELETE FROM chats WHERE session_id=?", (session_id,))
        c.execute("DELETE FROM meta WHERE key='last_session' AND value=?", (session_id,))
    prune_images()
    prune_files()


def save_image(sha256, jpeg: bytes):
    """Keep a resized copy of a photo without text, for the image model's second look."""
    path = images_dir() / f"{sha256}.jpg"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(jpeg)
        tmp.replace(path)


def load_image(sha256):
    try:
        return (images_dir() / f"{sha256}.jpg").read_bytes()
    except (FileNotFoundError, OSError):
        return None


def prune_images():
    """Delete saved photos that no document uses any more."""
    folder = data_dir() / "images"
    if not folder.exists():
        return
    used = {r[0] for r in _conn().execute("SELECT DISTINCT sha256 FROM documents")}
    for f in folder.glob("*.jpg"):
        if f.stem not in used:
            f.unlink(missing_ok=True)


# ---------------------------------------------------------------- keyword index (hybrid search)
# Embeddings find passages by meaning but are weak at exact codes, numbers and rare names
# ("INV-2041", "Bhandare"). A full-text index (SQLite FTS5, built in) finds those; search merges both.
_FTS = {"ok": False}


def _init_keyword_index(c):
    try:
        c.executescript("""
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content, content='chunks', content_rowid='id', tokenize='porter unicode61');
        CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content); END;
        CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES ('delete', old.id, old.content); END;
        CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE OF content ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES ('delete', old.id, old.content);
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content); END;
        """)
        indexed = c.execute("SELECT value FROM meta WHERE key='keyword_index'").fetchone()
        if not indexed:                                      # documents indexed before this existed
            c.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
            c.execute("INSERT OR REPLACE INTO meta VALUES ('keyword_index', '1')")
        _FTS["ok"] = True
    except sqlite3.OperationalError as e:                    # SQLite built without FTS5: meaning-only search
        print(f"Keyword search unavailable: {e}")
        _FTS["ok"] = False


_STOP = set("""a an the and or but if then of in on at to for from by with about into over as is are was were be been
being do does did done have has had having can could should would will shall may might must this that these those it its
i me my we our you your he she they them their his her what which who whom whose when where why how not no yes
there here all any some each such than too very just also only please tell show give find list explain describe
document documents file files pdf page pages say says said mention mentioned""".split())


def _match_query(text: str) -> str:
    """An FTS5 query from a question: its meaningful words OR'd; codes like INV-2041 as phrases."""
    terms = []
    for raw in re.findall(r"[\w][\w\-./@']*", text or ""):
        word = raw.strip(".'-/@").lower()
        if not word or word in _STOP or (len(word) < 3 and not word.isdigit()):
            continue
        parts = [p for p in re.split(r"[^\w]+", word) if p]
        if not parts:
            continue
        term = '"' + " ".join(parts) + '"'
        if term not in terms:
            terms.append(term)
    return " OR ".join(terms[:24])


def _keyword_hits(session_id, question, doc_ids, embed_model, top_k):
    """[(chunk id, bm25 rank)] best first; [] when there is nothing to match or no index."""
    query = _match_query(question)
    if not (_FTS["ok"] and query and doc_ids):
        return []
    marks = ",".join("?" * len(doc_ids))
    try:
        rows = _conn().execute(
            f"SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid JOIN documents d ON d.doc_id = c.doc_id "
            f"WHERE chunks_fts MATCH ? AND d.session_id=? AND d.embed_model=? AND c.doc_id IN ({marks}) "
            f"ORDER BY bm25(chunks_fts) LIMIT ?", (query, session_id, embed_model, *doc_ids, top_k)).fetchall()
    except sqlite3.OperationalError:
        return []
    return [r[0] for r in rows]


# ---------------------------------------------------------------- search
def _vector_hits(session_id, q, doc_ids, embed_model, top_k):
    marks = ",".join("?" * len(doc_ids))
    cur = _conn().execute(
        f"SELECT c.id, c.embedding FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
        f"WHERE d.session_id=? AND d.embed_model=? AND c.doc_id IN ({marks})",
        (session_id, embed_model, *doc_ids))
    best_scores = np.empty(0, dtype=np.float32)
    best_ids: list = []
    while True:
        rows = cur.fetchmany(SEARCH_BATCH)
        if not rows:
            break
        mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        if mat.shape[1] != q.shape[0]:
            continue
        scores = np.concatenate([best_scores, mat @ q])
        ids = best_ids + [r[0] for r in rows]
        keep = np.argsort(-scores)[:top_k]
        best_scores, best_ids = scores[keep], [ids[i] for i in keep]
    return best_ids


RRF_K = 60   # reciprocal rank fusion: a passage near the top of either list ranks high in the merged one


def search_chunks(session_id, query_embedding, doc_ids, embed_model, top_k=15, question=None):
    """Hybrid search: the passages closest in meaning, merged with the passages containing the
    question's exact words, codes and names (when `question` is given). Best first."""
    if not doc_ids:
        return []
    q = _normalise([query_embedding])[0]
    vector = _vector_hits(session_id, q, doc_ids, embed_model, top_k * 2)
    keyword = _keyword_hits(session_id, question, doc_ids, embed_model, top_k * 2) if question else []
    # Questions with codes, numbers or IDs ("INV-2041", "X7-QZ", "2026") lean on the exact matches.
    exact = bool(question) and bool(re.search(r"\b(?=[\w\-./]*\d)[\w\-./]{2,}\b|\b\w+[-_/.]\w+\b", question))
    fused = {}
    for ranks, weight in ((vector, 1.0), (keyword, 1.5 if exact else 1.0)):
        for rank, cid in enumerate(ranks):
            fused[cid] = fused.get(cid, 0.0) + weight / (RRF_K + rank + 1)
    both = set(vector) & set(keyword)
    order = sorted(fused, key=lambda cid: (-fused[cid], cid not in both))[:top_k] if keyword else vector[:top_k]
    if not order:
        return []
    marks = ",".join("?" * len(order))
    rows = {r[0]: r for r in _conn().execute(
        f"SELECT c.id, c.content, c.embedding, d.sha256 FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
        f"WHERE c.id IN ({marks})", order)}
    out = []
    for cid in order:
        if cid not in rows:
            continue
        _, content, emb, sha = rows[cid]
        vec = np.frombuffer(emb, dtype=np.float32)
        similarity = float(vec @ q) if vec.shape[0] == q.shape[0] else 0.0
        out.append({"content": content, "sha256": sha, "similarity": similarity,
                    "keyword": cid in keyword, "meaning": cid in vector})
    return out


# ---------------------------------------------------------------- notes for whole-document analysis
def get_notes(key: str):
    row = _conn().execute("SELECT notes FROM notes_cache WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def put_notes(key: str, notes: str):
    with _write() as c:
        c.execute("INSERT OR REPLACE INTO notes_cache VALUES (?,?,?)", (key, notes, time.time()))


# ---------------------------------------------------------------- chat history
def chat_title(question: str, limit: int = 40) -> str:
    """A tab title from the chat's first question: one line, cut at a word, at most `limit` characters."""
    text = " ".join((question or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0] or text[:limit]
    return cut.rstrip(" ,.;:?!") + "…"


def add_messages(session_id, pairs, chat_id=None, title=None):
    """Save messages to a chat. The chat is created on its first message, titled with the question
    (or the name the user gave it before asking)."""
    with _write() as c:
        now = time.time()
        if chat_id and not c.execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone():
            first_q = next((content for role, content in pairs if role == "user"), "")
            c.execute("INSERT INTO chats (chat_id, session_id, title, created_at) VALUES (?,?,?,?)", (chat_id, session_id, (title or "").strip()[:80] or chat_title(first_q), now))
        c.executemany("INSERT INTO messages (session_id, role, content, created_at, chat_id) VALUES (?,?,?,?,?)",
                      [(session_id, role, content, now + i * 1e-6, chat_id) for i, (role, content) in enumerate(pairs)])
        c.execute("INSERT OR REPLACE INTO meta VALUES ('last_session', ?)", (session_id,))


def recent_messages(session_id, chat_id, limit=6):
    """The chat's last messages (oldest first), for conversation memory."""
    if not chat_id:
        return []
    rows = _conn().execute("SELECT role, content FROM messages WHERE session_id=? AND chat_id=? "
                           "ORDER BY created_at DESC, id DESC LIMIT ?", (session_id, chat_id, limit)).fetchall()
    return [dict(r) for r in reversed(rows)]


def list_messages(session_id):
    rows = _conn().execute("SELECT id, role, content FROM messages WHERE session_id=? ORDER BY created_at, id",
                           (session_id,)).fetchall()
    return [dict(r) for r in rows]


def list_chats(session_id):
    """The workspace's chats, oldest first, each with its messages."""
    c = _conn()
    chats = [dict(r) for r in c.execute("SELECT chat_id, title, created_at, pinned FROM chats WHERE session_id=? "
                                        "ORDER BY created_at", (session_id,)).fetchall()]
    for chat in chats:
        chat["messages"] = [dict(r) for r in c.execute(
            "SELECT id, role, content FROM messages WHERE chat_id=? ORDER BY created_at, id", (chat["chat_id"],))]
    return chats


def delete_chat(session_id, chat_id):
    with _write() as c:
        c.execute("DELETE FROM messages WHERE session_id=? AND chat_id=?", (session_id, chat_id))
        c.execute("DELETE FROM chats WHERE session_id=? AND chat_id=?", (session_id, chat_id))


def first_chunks(session_id, doc_id, n=4):
    """The opening excerpts of a document, used to suggest questions about it."""
    rows = _conn().execute("SELECT c.content FROM chunks c JOIN documents d ON d.doc_id=c.doc_id "
                           "WHERE d.session_id=? AND d.doc_id=? ORDER BY c.idx LIMIT ?",
                           (session_id, doc_id, n)).fetchall()
    return [r[0] for r in rows]


def last_session():
    row = _conn().execute("SELECT value FROM meta WHERE key='last_session'").fetchone()
    return row[0] if row else None


def delete_all():
    """Erase every document, chunk, embedding and chat message. VACUUM and a WAL checkpoint make
    SQLite rewrite the file, so deleted text doesn't linger in free pages or the write-ahead log."""
    with _write() as c:
        c.execute("DELETE FROM chunks")
        c.execute("DELETE FROM notes_cache")
        c.execute("DELETE FROM documents")
        c.execute("DELETE FROM messages")
        c.execute("DELETE FROM chats")
        c.execute("DELETE FROM meta")
    with _write_lock:
        conn = _conn()
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.rmtree(data_dir() / "images", ignore_errors=True)
    shutil.rmtree(data_dir() / "files", ignore_errors=True)
