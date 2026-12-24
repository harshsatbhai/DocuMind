"""Where Tesseract (OCR) is installed. Kept apart from the document reader so the engine can
answer "is OCR available?" at startup without loading the reader's heavy libraries."""
import os
import shutil

# Apps opened from Finder/Start menu don't get the shell's PATH, so Homebrew's /opt/homebrew/bin is
# invisible to them: look in the usual install locations explicitly.
_TESSERACT_CANDIDATES = [
    os.environ.get("TESSERACT_CMD", ""),
    "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]

_found = None


def tesseract_path():
    global _found
    if _found is None:
        _found = shutil.which("tesseract") or next(
            (c for c in _TESSERACT_CANDIDATES if c and os.path.isfile(c)), "")
    return _found or None


def ocr_available() -> bool:
    return tesseract_path() is not None
