"""Files the user attaches to a message, read into text for one turn. The text stays on this computer.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from pathlib import Path
import threading

from .config import JarvisError
from .document_extract import MAX_DOCUMENT_BYTES, DocumentError, extract_document


MAX_TEXT_BYTES = 1024 * 1024


def read_text(path):
    """The file's text. Raises DocumentError with a reason the user can act on."""
    path = Path(path)
    suffix = path.suffix.lower()
    is_document = suffix in {".pdf", ".docx"}
    limit = MAX_DOCUMENT_BYTES if is_document else MAX_TEXT_BYTES
    if not path.is_file():
        raise DocumentError("missing", "The file is missing or is not a regular file.")
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise DocumentError("size_limit", f"The file is larger than {limit // (1024 * 1024)} MiB.")
    if is_document:
        passages, warning = extract_document(suffix, data)
        text = "\n\n".join(f"[{location}]\n{body}" for _, location, body in passages)
        if warning is not None:
            if not text:
                raise DocumentError(*warning)
            text = f"[{warning[1]}]\n\n{text}"
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = "\0"
        if "\0" in text:
            raise DocumentError("unreadable", "Jarvis can read PDF, .docx and UTF-8 text files.")
    if not text.strip():
        raise DocumentError("no_text", "The file has no text.")
    # A PDF can hold characters that cannot be sent as UTF-8.
    return text.encode("utf-8", errors="replace").decode("utf-8")


class AttachedFile:
    """One attached file. It is read on its own thread, because a long PDF takes seconds."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.text = self.error = ""
        self._done = threading.Event()
        threading.Thread(target=self._read, name="jarvis-attachment", daemon=True).start()

    def _read(self):
        try:
            self.text = read_text(self.path)
        except JarvisError as exc:
            self.error = str(exc)
        except OSError:
            self.error = "Check that the file exists and that no other app has it locked."
        except Exception as exc:
            self.error = f"The file could not be read ({type(exc).__name__})."
        finally:
            self._done.set()

    def wait(self, seconds):
        """True when reading has ended, with either text or an error."""
        return self._done.wait(seconds)

    def for_turn(self):
        return {"name": self.name, "text": self.text}
