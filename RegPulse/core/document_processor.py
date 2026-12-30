"""
Document Processor
==================
Handles ingestion of regulation documents arriving in the inbox folder.

Supported formats:
  - PDF  → passed directly to Docling
  - DOCX → passed directly to Docling (handles Word natively)
  - EML  → email metadata + body converted to PDF, then Docling
  - TXT  → plain text converted to PDF, then Docling

After parsing, Docling's HybridChunker splits the document into
semantically coherent chunks ready for ChromaDB ingestion.
"""

import email
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Supported file types
# ─────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".eml", ".txt"}

# Cached Docling converter (avoids reloading models per file)
_converter: Optional[object] = None


def _get_converter():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter

        _converter = DocumentConverter()
    return _converter


# ─────────────────────────────────────────────────────────────────
# Deduplication helper
# ─────────────────────────────────────────────────────────────────

def get_file_hash(filepath: str) -> str:
    """Return SHA-256 hex digest of a file (used for deduplication)."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


# ─────────────────────────────────────────────────────────────────
# Text conversion (TXT → PDF for Docling)
# ─────────────────────────────────────────────────────────────────

def _convert_txt_to_pdf(filepath: str, output_dir: str) -> str:
    """
    Convert a plain text file to PDF for Docling processing.
    Returns path to the output .pdf file.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    path = Path(filepath)
    output_path = Path(output_dir) / (path.stem + ".pdf")

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text_content = f.read()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    story = []

    for para in text_content.split("\n\n"):
        para = para.strip()
        if para:
            safe_para = escape(para).replace("\n", "<br/>")
            if para.isupper() and len(para) < 80:
                story.append(Paragraph(f"<b>{safe_para}</b>", styles["Heading3"]))
            else:
                story.append(Paragraph(safe_para, styles["Normal"]))
            story.append(Spacer(1, 0.1 * inch))

    doc.build(story)
    logger.info(f"[DocumentProcessor] Converted TXT to PDF → {output_path.name}")
    return str(output_path)


# ─────────────────────────────────────────────────────────────────
# Email conversion (EML → PDF for Docling)
# ─────────────────────────────────────────────────────────────────

def _convert_eml_to_pdf(filepath: str, output_dir: str) -> str:
    """
    Parse an .eml file and convert it to a PDF for Docling processing.
    Preserves email metadata (From, Subject, Date) and body text.
    Returns path to the output .pdf file.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    path = Path(filepath)
    output_path = Path(output_dir) / (path.stem + "_email.pdf")

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        msg = email.message_from_file(f)

    from_addr = escape(msg.get("From", "Unknown"))
    subject = escape(msg.get("Subject", "No Subject"))
    date_sent = escape(msg.get("Date", "Unknown Date"))

    body_text = ""
    for part in msg.walk():
        if part.get_content_type() == "text/plain":
            payload = part.get_payload(decode=True)
            if payload:
                body_text += payload.decode("utf-8", errors="ignore")

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )

    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"<b>From:</b> {from_addr}", styles["Normal"]),
        Paragraph(f"<b>Subject:</b> {subject}", styles["Normal"]),
        Paragraph(f"<b>Date:</b> {date_sent}", styles["Normal"]),
        Spacer(1, 0.2 * inch),
        Paragraph("─" * 60, styles["Normal"]),
        Spacer(1, 0.2 * inch),
    ]

    for para in body_text.split("\n\n"):
        para = para.strip()
        if para:
            safe_para = escape(para).replace("\n", "<br/>")
            story.append(Paragraph(safe_para, styles["Normal"]))
            story.append(Spacer(1, 0.1 * inch))

    doc.build(story)
    logger.info(f"[DocumentProcessor] Converted email to PDF → {output_path.name}")
    return str(output_path)


# ─────────────────────────────────────────────────────────────────
# Prepare file for Docling
# ─────────────────────────────────────────────────────────────────

def prepare_file(filepath: str, scratch_dir: str) -> str:
    """
    Convert/prepare a file so Docling can parse it.
    - TXT → convert to PDF (Docling doesn't support raw TXT)
    - EML → convert to PDF
    - PDF / DOCX → use as-is (Docling handles these natively)
    """
    ext = Path(filepath).suffix.lower()

    if ext == ".txt":
        return _convert_txt_to_pdf(filepath, scratch_dir)

    if ext == ".eml":
        return _convert_eml_to_pdf(filepath, scratch_dir)

    return filepath


# ─────────────────────────────────────────────────────────────────
# Docling chunking
# ─────────────────────────────────────────────────────────────────

def chunk_document(filepath: str) -> Tuple[List[str], Dict]:
    """
    Parse and chunk a document using Docling's HybridChunker.

    Returns:
        chunk_texts  — list of text strings, one per chunk
        metadata     — dict with title, source_file, page_count
    """
    from docling.chunking import HybridChunker

    logger.info(f"[DocumentProcessor] Chunking: {Path(filepath).name}")

    converter = _get_converter()
    result = converter.convert(filepath)
    doc = result.document

    metadata = {
        "title": getattr(doc, "name", None) or Path(filepath).stem,
        "source_file": filepath,
        "page_count": len(doc.pages) if hasattr(doc, "pages") else 0,
    }

    chunker = HybridChunker(max_tokens=300, merge_peers=True)
    raw_chunks = list(chunker.chunk(doc))
    chunk_texts = [c.text for c in raw_chunks if c.text and c.text.strip()]

    logger.info(
        f"[DocumentProcessor] {metadata['title']} → {len(chunk_texts)} chunks "
        f"({metadata['page_count']} pages)"
    )
    return chunk_texts, metadata