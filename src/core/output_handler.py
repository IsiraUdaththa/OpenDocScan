import os
from PIL import Image
from typing import List, Optional
from io import BytesIO
from PyPDF2 import PdfReader, PdfWriter


def _confirm_overwrite(path: str):
    if os.path.exists(path):
        print(f"[INFO] Output path already exists: {path}")
        print("Press Ctrl-C to quit.")
        print("Press Enter to continue and overwrite...")
        input()


def _save_images(pages: List[Image.Image], output_path: str):
    ext = os.path.splitext(output_path)[1].lower()
    base, _ = os.path.splitext(output_path)

    if len(pages) == 1:
        pages[0].save(output_path)
    else:
        for i, page in enumerate(pages):
            page_path = f"{base}_page_{i + 1}{ext}"
            page.save(page_path)


def _save_pdf_with_metadata(
    pages: List[Image.Image], output_path: str, metadata: Optional[dict] = None
):
    if not pages:
        raise ValueError("No pages to save.")

    # Save images to in-memory PDF
    pdf_bytes = BytesIO()
    rgb_pages = [p.convert("RGB") for p in pages]
    rgb_pages[0].save(
        pdf_bytes, format="PDF", save_all=True, append_images=rgb_pages[1:]
    )
    pdf_bytes.seek(0)

    # Add metadata (if any)
    if metadata:
        reader = PdfReader(pdf_bytes)
        writer = PdfWriter()
        writer.append_pages_from_reader(reader)

        cleaned_metadata = {f"/{k.capitalize()}": str(v) for k, v in metadata.items()}
        writer.add_metadata(cleaned_metadata)

        with open(output_path, "wb") as f:
            writer.write(f)
    else:
        with open(output_path, "wb") as f:
            f.write(pdf_bytes.read())


def save_output(
    processed_pages: List[Image.Image],
    output_path: str,
    metadata: Optional[dict] = None,
):
    """
    Save the processed pages to the specified output path.

    Args:
        processed_pages (List[Image.Image]): List of images to save.
        output_path (str): Output file path (PDF or image).
        metadata (Optional[dict]): Optional PDF metadata like {'title': ..., 'author': ...}
    """
    output_path = os.path.abspath(output_path)
    _confirm_overwrite(output_path)

    if not processed_pages:
        raise ValueError("No pages to save.")

    ext = os.path.splitext(output_path)[1].lower()

    if ext == ".pdf":
        _save_pdf_with_metadata(processed_pages, output_path, metadata)

    elif ext in (".jpg", ".jpeg", ".png", ".tiff"):
        _save_images(processed_pages, output_path)

    else:
        raise ValueError(f"Unsupported output file type: {ext}")
