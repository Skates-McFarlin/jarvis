"""Bounded, local text extraction from PDF and Office Open XML."""

import io
import re
import xml.etree.ElementTree as ET
import zipfile

from .config import JarvisError


MAX_DOCUMENT_BYTES = 25 * 1024 * 1024
MAX_XML_BYTES = 8 * 1024 * 1024
MAX_TEXT_CHARS = 1_000_000
MAX_PDF_PAGES = 300
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
STRICT_W = "{http://purl.oclc.org/ooxml/wordprocessingml/main}"


class DocumentError(JarvisError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def extract_pdf(data, *, stop=None):
    try:
        from pypdf import PdfReader, apply_configuration
    except ImportError:
        raise DocumentError("parser_unavailable", "Install the pinned pypdf dependency to index PDFs.") from None
    stream_limit = 8 * 1024 * 1024
    limits = dict(
        maximum_declared_stream_length=MAX_DOCUMENT_BYTES,
        page_tree_maximum_entries=MAX_PDF_PAGES * 2,
        page_tree_maximum_depth=32,
        array_based_stream_maximum_output_length=stream_limit,
        zlib_maximum_output_length=stream_limit,
        lzw_maximum_output_length=stream_limit,
        run_length_maximum_output_length=stream_limit,
        brotli_maximum_output_length=stream_limit,
        jbig2_maximum_output_length=stream_limit,
        stream_decoding_work_maximum_length=stream_limit * 4,
        xform_maximum_invocations_per_extraction=200,
        jbig2dec_binary=None,
        disable_legacy_handling=True,
    )
    passages, textless, total = [], [], 0
    with apply_configuration(**limits):
        reader = PdfReader(io.BytesIO(data), root_object_recovery_limit=1000)
        if reader.is_encrypted:
            raise DocumentError("encrypted", "PDF is encrypted. Provide an unlocked copy.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentError("size_limit", f"PDF exceeds {MAX_PDF_PAGES} pages. Split it into smaller files.")
        for number, page in enumerate(reader.pages, 1):
            if stop is not None and stop.is_set():
                raise InterruptedError("canceled")
            body = (page.extract_text() or "").replace("\0", "").strip()
            total += len(body)
            if total > MAX_TEXT_CHARS:
                raise DocumentError("size_limit", "Extracted PDF text exceeds the character limit. Split the file.")
            if body:
                passages.append((f"Page {number}", f"page {number}", body))
            elif page.get("/Contents") is not None:
                textless.append(number)
    warning = None
    if textless or (not passages and len(reader.pages)):
        pages = ", ".join(map(str, textless[:20]))
        location = f" on page(s) {pages}{' and others' if len(textless) > 20 else ''}" if pages else ""
        warning = ("needs_ocr", f"No extractable text{location}. Scanned pages need OCR.")
    return passages, warning


class WordTree(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise DocumentError("corrupt", "Word XML contains a prohibited document type declaration.")


def word_xml(archive, name):
    info = archive.getinfo(name)
    if info.flag_bits & 1:
        raise DocumentError("encrypted", "Word file is encrypted. Provide an unlocked copy.")
    if info.file_size > MAX_XML_BYTES:
        raise DocumentError("size_limit", "Word XML exceeds the extraction limit. Split the file.")
    with archive.open(info) as source:
        data = source.read(MAX_XML_BYTES + 1)
    if len(data) > MAX_XML_BYTES:
        raise DocumentError("size_limit", "Word XML exceeds the extraction limit. Split the file.")
    root = ET.fromstring(data, parser=ET.XMLParser(target=WordTree()))
    if root.tag.startswith(STRICT_W):
        for node in root.iter():
            node.tag = node.tag.replace(STRICT_W, W, 1)
            for key in list(node.attrib):
                if key.startswith(STRICT_W):
                    node.set(key.replace(STRICT_W, W, 1), node.attrib.pop(key))
    return root


def is_heading(props, style_parents):
    if props is None:
        return False
    outline = props.find(f"{W}outlineLvl")
    if outline is not None:
        return outline.get(f"{W}val") in "0 1 2 3 4 5 6 7 8".split()
    style = props.find(f"{W}pStyle")
    style_id = style.get(f"{W}val", "") if style is not None else ""
    visited = set()
    while style_id and style_id not in visited:
        if re.fullmatch(r"heading[1-9]", style_id, re.I):
            return True
        visited.add(style_id)
        style_id, has_outline = style_parents.get(style_id, ("", False))
        if has_outline:
            return True
    return False


def paragraph_text(node):
    return "".join(
        item.text or "" if item.tag == f"{W}t" else " "
        for item in node.iter()
        if item.tag in {f"{W}t", f"{W}tab", f"{W}br", f"{W}cr"}
    ).strip()


def extract_word(data):
    if data.startswith(bytes.fromhex("D0 CF 11 E0 A1 B1 1A E1")):
        raise DocumentError("encrypted", "Word file is encrypted or uses legacy Word storage. Save an unlocked .docx copy.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        document = word_xml(archive, "word/document.xml")
        styles = word_xml(archive, "word/styles.xml") if "word/styles.xml" in archive.NameToInfo else None
    body = document.find(f"{W}body")
    if body is None:
        raise DocumentError("corrupt", "Word document is missing its main text body.")
    parents = {}
    if styles is not None:
        for style in styles.findall(f"{W}style"):
            base = style.find(f"{W}basedOn")
            parents[style.get(f"{W}styleId", "")] = (
                base.get(f"{W}val", "") if base is not None else "",
                is_heading(style.find(f"{W}pPr"), {}),
            )

    passages, heading, paragraph, table, total = [], "", 0, 0, 0
    for block in body:
        if block.tag == f"{W}p":
            paragraph += 1
            text = paragraph_text(block)
            if not text:
                continue
            if is_heading(block.find(f"{W}pPr"), parents):
                heading = text[:160]
            passages.append((heading, f"paragraph {paragraph}", text))
            total += len(text)
        elif block.tag == f"{W}tbl":
            table += 1
            for row_number, row in enumerate(block.findall(f"{W}tr"), 1):
                cells = [" ".join(filter(None, map(paragraph_text, cell.findall(f"{W}p"))))
                         for cell in row.findall(f"{W}tc")]
                if any(cells):
                    text = " | ".join(cells)
                    passages.append((heading, f"table {table}, row {row_number}", text))
                    total += len(text)
                if total > MAX_TEXT_CHARS:
                    break
        if total > MAX_TEXT_CHARS:
            raise DocumentError("size_limit", "Extracted Word text exceeds the character limit. Split the file.")
    warning = None if passages else ("no_text", "Word document has no extractable body text.")
    return passages, warning


def extract_document(suffix, data, *, stop=None):
    try:
        return extract_pdf(data, stop=stop) if suffix == ".pdf" else extract_word(data)
    except (DocumentError, InterruptedError):
        raise
    except Exception as exc:
        # Third-party readers can raise different exceptions for malformed streams.
        detail = "PDF" if suffix == ".pdf" else "Word document"
        raise DocumentError("corrupt", f"{detail} is corrupt or could not be parsed ({type(exc).__name__}).") from None
