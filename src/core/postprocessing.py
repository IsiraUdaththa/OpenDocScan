import os
from typing import List, Optional
from PIL import Image, ImageDraw, ImageFont


# Try to load a default system font
def _load_font(font_size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", font_size)
        except Exception:
            return ImageFont.load_default()


def _get_text_position(
    img_width: int,
    img_height: int,
    text_width: int,
    text_height: int,
    position: str = "bottom-right",
    margin: int = 20,
) -> tuple[int, int]:
    if position == "bottom-right":
        return img_width - text_width - margin, img_height - text_height - margin
    elif position == "bottom-left":
        return margin, img_height - text_height - margin
    elif position == "top-right":
        return img_width - text_width - margin, margin
    elif position == "top-left":
        return margin, margin
    elif position == "center":
        return (img_width - text_width) // 2, (img_height - text_height) // 2
    else:
        raise ValueError(f"Unsupported position: {position}")


def add_page_numbers(
    pages: List[Image.Image], position: str = "bottom-right"
) -> List[Image.Image]:
    """
    Adds page numbers to a list of images.

    Args:
        pages (List[Image.Image]): List of images to annotate.
        position (str): Position of the page number text (e.g. 'bottom-right').

    Returns:
        List[Image.Image]: List of images with page numbers added.
    """
    total = len(pages)
    numbered_pages = []

    for idx, img in enumerate(pages):
        img = img.copy()
        draw = ImageDraw.Draw(img)
        width, height = img.size

        font_size = int(height * 0.025)
        font = _load_font(font_size)

        text = f"Page {idx + 1} of {total}"
        _, _, text_width, text_height = draw.textbbox((0, 0), text=text, font=font)
        x, y = _get_text_position(width, height, text_width, text_height, position)

        padding = 5
        bg_rect = [
            x - padding,
            y - padding,
            x + text_width + padding,
            y + text_height + padding,
        ]
        draw.rectangle(bg_rect, fill=(255, 255, 255, 200))  # light background

        draw.text((x, y), text, font=font, fill=(0, 0, 0))  # black text

        numbered_pages.append(img)

    return numbered_pages


def add_watermark(
    pages: List[Image.Image],
    text: str = "Confidential",
    position: str = "center",
    opacity: int = 100,
) -> Image.Image:
    """
    Adds a watermark to a single image.

    Args:
        image (Image.Image): The image to watermark.
        text (str): Watermark text.
        position (str): Position (e.g. 'center', 'bottom-right').
        opacity (int): Opacity of the watermark text (0-255).

    Returns:
        Image.Image: Image with watermark.
    """
    total = len(pages)
    processed_pages = []

    for i, img in enumerate(pages):
        # img = image.copy()
        draw = ImageDraw.Draw(img)
        width, height = img.size

        font_size = int(height * 0.02)
        font = _load_font(font_size)

        _, _, text_width, text_height = draw.textbbox((0, 0), text=text, font=font)
        x, y = _get_text_position(width, height, text_width, text_height, position)

        padding = 8
        rect_coords = [
            x - padding,
            y - padding,
            x + text_width + padding,
            y + text_height + padding,
        ]
        draw.rectangle(rect_coords, fill=(255, 255, 255, int(opacity * 0.8)))

        draw.text((x, y), text, font=font, fill=(100, 100, 100, opacity))
        processed_pages.append(img)

    return processed_pages
