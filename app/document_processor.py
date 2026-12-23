
# from pypdf import PdfReader
# from pathlib import Path


# def extract_text_from_pdf(file_path: str) -> str:
#     """Extract text from a PDF file."""

#     pdf_path = Path(file_path)
#     reader = PdfReader(str(pdf_path))

#     extracted_pages = []

#     for page_number, page in enumerate(reader.pages, start=1):
#         page_text = page.extract_text() or ""

#         if page_text.strip():
#             extracted_pages.append(
#                 f"[Page {page_number}]\n{page_text}"
#             )

#     return "\n\n".join(extracted_pages)
import io
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF, falling back to OCR for scanned or hybrid pages."""

    pdf_path = Path(file_path)
    doc = pymupdf.open(str(pdf_path))
    extracted_pages = []

    try:
        for page_number, page in enumerate(doc, start=1):
            # 1. Try fast native text extraction first
            page_text = (page.get_text("text") or "").strip()

            # 2. If the page has little/no digital text (scanned or hybrid page), run OCR
            if len(page_text) < 100:
                pixmap = page.get_pixmap(dpi=200)
                image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                ocr_text = (pytesseract.image_to_string(image) or "").strip()

                # Keep the OCR result if it extracted more text than native extraction
                if len(ocr_text) > len(page_text):
                    page_text = ocr_text

            if page_text:
                extracted_pages.append(
                    f"[Page {page_number}]\n{page_text}"
                )
    finally:
        doc.close()

    return "\n\n".join(extracted_pages)
