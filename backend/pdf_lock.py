"""pdfium (the PDF engine) is not thread-safe. Every call into it, from indexing or the file
viewer, holds this lock; two PDFs at once would otherwise crash the engine."""
import threading

PDFIUM = threading.RLock()
