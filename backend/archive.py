"""ZIP uploads: unpack an archive in memory and hand back every file DocuMind can read.

Folders inside the ZIP (a project, a codebase, a folder of reports) keep their paths, so each file is
indexed under a name like "project/src/app.py". ZIPs inside the ZIP are opened too (a few levels deep).
Nothing is written to disk. Noise and secrets are skipped: hidden files (.env, .DS_Store), version
control and dependency folders (.git, node_modules, virtual environments), caches, lock files and
minified code. Limits on file count and total size protect against "ZIP bombs".
"""
import io
import os
import zipfile

SUPPORTED_EXTS = {
    # documents, spreadsheets, presentations
    ".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm", ".xlsx", ".csv", ".tsv", ".pptx",
    # images (OCR or the image model)
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp",
    # code
    ".py", ".pyw", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".java", ".kt", ".kts", ".scala", ".go",
    ".rs", ".swift", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".cs", ".php", ".rb", ".lua", ".pl", ".r",
    ".ex", ".exs", ".hs", ".sol", ".proto", ".ps1", ".sh", ".bash", ".zsh", ".sql", ".css", ".scss",
    # config and logs
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml", ".properties", ".log",
}
SUPPORTED_NAMES = {"dockerfile", "makefile", "readme", "license"}

SKIP_DIRS = {
    "__macosx", ".git", ".svn", ".hg", "node_modules", "bower_components", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".next", ".nuxt", ".gradle", ".idea", ".vscode",
    ".terraform", ".cache", "site-packages",
}
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock",
              "composer.lock", "gemfile.lock", "go.sum", "thumbs.db", "desktop.ini"}

MAX_FILES = 1000                       # files indexed from one ZIP (nested ZIPs included)
MAX_TOTAL_BYTES = 1024 * 1024 * 1024   # 1 GB unpacked
MAX_FILE_BYTES = 100 * 1024 * 1024     # any one file inside
MAX_DEPTH = 3                          # ZIP inside ZIP inside ZIP


class ArchiveError(ValueError):
    pass


def is_zip(filename: str) -> bool:
    return filename.lower().endswith(".zip")


def _readable(name: str) -> bool:
    base = os.path.basename(name).lower()
    ext = os.path.splitext(base)[1]
    return ext in SUPPORTED_EXTS or base in SUPPORTED_NAMES


def _skipped_path(path: str) -> bool:
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if any(p.lower() in SKIP_DIRS for p in parts[:-1]):
        return True
    base = parts[-1] if parts else ""
    low = base.lower()
    return (not base or base.startswith(".") or low in SKIP_FILES
            or low.endswith((".min.js", ".min.css", ".map")))


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, budget: int) -> bytes:
    """Read one member, counting the real bytes (a ZIP can lie about sizes)."""
    limit = min(MAX_FILE_BYTES, budget)
    out = io.BytesIO()
    with zf.open(info) as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            out.write(block)
            if out.tell() > limit:
                raise OverflowError
    return out.getvalue()


def extract(data: bytes, filename: str):
    """Returns (files, skipped): files = [(name, bytes)], skipped = {"unsupported": n, "hidden": n, "too_large": n}."""
    files, skipped = [], {"unsupported": 0, "hidden": 0, "too_large": 0}
    used = [0]
    stem = os.path.splitext(os.path.basename(filename))[0] or "archive"

    def walk(blob: bytes, prefix: str, depth: int):
        try:
            zf = zipfile.ZipFile(io.BytesIO(blob))
        except zipfile.BadZipFile:
            raise ArchiveError(f"{filename} isn't a valid ZIP file.")
        with zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            for info in infos:
                path = info.filename.replace("\\", "/").lstrip("/")
                if ".." in path.split("/"):
                    skipped["hidden"] += 1
                    continue
                if _skipped_path(path):
                    skipped["hidden"] += 1
                    continue
                nested = is_zip(path) and depth < MAX_DEPTH
                if not nested and not _readable(path):
                    skipped["unsupported"] += 1
                    continue
                if info.flag_bits & 0x1:
                    raise ArchiveError(f"{filename} is password-protected. Unzip it and upload the files instead.")
                if len(files) >= MAX_FILES:
                    raise ArchiveError(f"{filename} has more than {MAX_FILES} readable files. "
                                       "Split it into smaller ZIPs and upload them separately.")
                try:
                    content = _read_member(zf, info, MAX_TOTAL_BYTES - used[0])
                except OverflowError:
                    if used[0] >= MAX_TOTAL_BYTES - MAX_FILE_BYTES:
                        raise ArchiveError(f"{filename} unpacks to more than 1 GB. Split it into smaller ZIPs.")
                    skipped["too_large"] += 1
                    continue
                used[0] += len(content)
                name = f"{prefix}{path}"
                if nested:
                    walk(content, f"{prefix}{os.path.splitext(path)[0]}/", depth + 1)
                elif content.strip():
                    files.append((name, content))
                else:
                    skipped["unsupported"] += 1   # empty file

    walk(data, "", 1)
    # Files at the ZIP's top level get the ZIP's name as their folder, so they're easy to tell apart.
    files = [(n if "/" in n else f"{stem}/{n}", b) for n, b in files]
    return files, skipped


MAX_DROP_ZIPS = 5      # ZIPs dropped on the window at once
MAX_DROP_FOLDERS = 5   # folders dropped on the window at once


def walk_folder(folder: str):
    """A folder dropped on the window: every readable file in it and its sub-folders, named by its path
    inside the folder ("project/src/app.py"). ZIPs inside are opened too. Same skip rules and limits
    as a ZIP (hidden files, .git, node_modules, lock files...). Links are not followed.
    Returns (files, skipped) like extract()."""
    root = os.path.abspath(folder)
    top = os.path.basename(root.rstrip(os.sep)) or "folder"
    files, skipped = [], {"unsupported": 0, "hidden": 0, "too_large": 0}
    used = 0
    for here, dirs, names in os.walk(root, followlinks=False):
        rel_dir = os.path.relpath(here, root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/") + "/"
        kept_dirs = []
        for d in sorted(dirs):
            if d.lower() in SKIP_DIRS or d.startswith("."):
                skipped["hidden"] += 1
            else:
                kept_dirs.append(d)
        dirs[:] = kept_dirs                              # don't walk into skipped folders
        for name in sorted(names):
            full = os.path.join(here, name)
            rel = f"{top}/{rel_dir}{name}"
            if os.path.islink(full) or _skipped_path(rel):
                skipped["hidden"] += 1
                continue
            nested = is_zip(name)
            if not nested and not _readable(name):
                skipped["unsupported"] += 1
                continue
            try:
                size = os.path.getsize(full)
            except OSError:
                continue
            if size > MAX_FILE_BYTES:
                skipped["too_large"] += 1
                continue
            if used + size > MAX_TOTAL_BYTES:
                raise ArchiveError(f"The folder {top} has more than 1 GB of files DocuMind can read. "
                                   "Drop smaller folders.")
            if len(files) >= MAX_FILES:
                raise ArchiveError(f"The folder {top} has more than {MAX_FILES} readable files. "
                                   "Drop smaller folders.")
            try:
                with open(full, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            used += len(data)
            if nested:
                inner, inner_skipped = extract(data, name)
                stem = os.path.splitext(name)[0]
                for n, b in inner:
                    n = n.split("/", 1)[1] if n.startswith(stem + "/") else n
                    files.append((f"{top}/{rel_dir}{stem}/{n}", b))
                for k, v in inner_skipped.items():
                    skipped[k] = skipped.get(k, 0) + v
            elif data.strip():
                files.append((rel, data))
            else:
                skipped["unsupported"] += 1
    return files, skipped
