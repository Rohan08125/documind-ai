"""Extract bounded, page-scoped text from a PDF held in memory."""

from hashlib import sha256
import re
import unicodedata

import pymupdf


class DocumentError(ValueError):
    """An upload failed validation or exceeded a corpus limit."""


def subject_marks(page: pymupdf.Page, text: str) -> str:
    """Preserve subject names paired with the explicit total column in ruled marksheets."""
    if not all(re.search(rf"\b{term}\b", text, re.I) for term in ("subject", "marks", "total")):
        return ""
    sections = []
    for table in page.find_tables(strategy="lines").tables:
        rows = [[" ".join((cell or "").split()) for cell in row] for row in table.extract()]
        subject_column = None
        for index, row in enumerate(rows):
            labels = [cell.casefold() for cell in row]
            if "subject" in labels:
                subject_column = labels.index("subject")
            if subject_column is None or "total" not in labels:
                continue
            total_column = labels.index("total")
            if total_column == subject_column:
                continue
            marks = []
            for entry in rows[index + 1:]:
                subject, total = entry[subject_column], entry[total_column]
                if not re.search(r"[^\W\d_]", subject) or re.match(
                    r"^(?:grand\s+)?(?:total|aggregate|result|percentage)\b", subject, re.I
                ):
                    break
                mark = r"\d{1,3}(?:\.\d+)?(?:\s*/\s*\d{1,3})?(?:\s*[A-Z])?"
                if "|" not in subject and re.fullmatch(mark, total):
                    marks.append(f"Subject marks | {subject} | Total: {total}")
            if marks:
                sections.append("\n".join(marks))
            break
    return "\n\n".join(sections)


def identify(name: str, data: bytes) -> tuple[str, str]:
    """Return a safe display name and a stable content digest."""
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C"))
    if not name.lower().endswith(".pdf") or not data.startswith(b"%PDF-"):
        raise DocumentError("Upload a valid PDF file.")
    return name[:116] + ".pdf" if len(name) > 120 else name, sha256(data).hexdigest()


def extract(data: bytes, max_pages: int) -> tuple[int, list[tuple[int, str]]]:
    """Extract text without executing PDF scripts or exporting attachments."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise DocumentError("Encrypted PDFs are unsupported.")
            if not 0 < len(pdf) <= max_pages:
                raise DocumentError(f"PDF must contain between 1 and {max_pages} pages.")
            pages = []
            characters = 0
            for number, page in enumerate(pdf, 1):
                value = "\n\n".join(" ".join(block[4].split())
                                     for block in page.get_text("blocks", sort=True) if block[6] == 0)
                marks = subject_marks(page, value)
                if marks:
                    value = f"{marks}\n\n{value}"
                characters += len(value)
                if characters > 2_000_000:
                    raise DocumentError("PDF contains too much extracted text.")
                if value.strip():
                    pages.append((number, value))
            if not pages:
                raise DocumentError("No selectable text was found. OCR is unavailable.")
            return len(pdf), pages
    except (RuntimeError, ValueError) as exc:
        if isinstance(exc, DocumentError):
            raise
        raise DocumentError("The PDF could not be read.") from exc
