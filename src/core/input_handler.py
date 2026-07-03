import os

from PIL import Image, UnidentifiedImageError
from pdf2image import convert_from_path

# Supported input types
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tiff", ".bmp")
SUPPORTED_FILE_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS + (".pdf",)


def load_input(input_path: str) -> list:
    """
    Load input from a file, multi-page PDF/TIFF, or directory of images.

    Args:
        input_path (str): Path to a file or folder.

    Returns:
        List[Image.Image]: A list of PIL Image objects ready for processing.

    Raises:
        FileNotFoundError: If the input path doesn't exist.
        ValueError: If the file type is unsupported.
        UnidentifiedImageError: If an image can't be opened.
    """
    input_path = os.path.abspath(input_path)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if os.path.isdir(input_path):
        # Handle directory of images
        image_files = sorted(
            [
                os.path.join(input_path, f)
                for f in os.listdir(input_path)
                if f.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
            ]
        )

        if not image_files:
            raise ValueError(
                f"No supported image files found in directory: {input_path}"
            )

        images = []
        for file_path in image_files:
            try:
                img = Image.open(file_path)
                img.load()  # Force-load to catch corrupt files
                images.append(img)
            except UnidentifiedImageError:
                raise UnidentifiedImageError(f"Cannot open image: {file_path}")
        return images

    elif input_path.lower().endswith(".pdf"):
        # Convert PDF pages to images
        return convert_from_path(input_path)

    elif input_path.lower().endswith(".tiff"):
        # Handle multi-page TIFFs
        images = []
        with Image.open(input_path) as img:
            try:
                while True:
                    frame = img.copy()
                    images.append(frame)
                    img.seek(len(images))  # Move to next frame
            except EOFError:
                pass
        return images

    elif input_path.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
        # Single image file
        try:
            img = Image.open(input_path)
            img.load()
            return [img]
        except UnidentifiedImageError:
            raise UnidentifiedImageError(f"Cannot open image file: {input_path}")

    else:
        raise ValueError(f"Unsupported file type: {input_path}")


def save_output(processed_pages: list, output_path: str):
    """
    Saves the final PDF (in bytes) to the specified output path.
    """
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path):
        print("[INFO] Output path already exists!")
        print("Press Ctrl-C to quit.")
        print("Press Enter to continue and overwrite...")
        input()

    if not processed_pages:
        raise ValueError("No pages to save.")

    ext = os.path.splitext(output_path)[1].lower()

    if ext == ".pdf":
        processed_pages = [page.convert("RGB") for page in processed_pages]
        processed_pages[0].save(
            output_path, save_all=True, append_images=processed_pages[1:]
        )
        return output_path

    elif ext in [".jpg", ".jpeg", ".png", ".tiff"]:
        if len(processed_pages) == 1:
            processed_pages[0].save(output_path)
        else:
            base, _ = os.path.splitext(output_path)
            for i, page in enumerate(processed_pages):
                page_path = f"{base}_page_{i + 1}{ext}"
                page.save(page_path)
    else:
        raise ValueError(f"Unsupported output file type: {ext}")
