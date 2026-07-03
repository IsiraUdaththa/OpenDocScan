from core.input_handler import load_input
from core.preprocessing import cv_to_pil, deskew_image, auto_crop, auto_deskew
from core.filters import customfilter
from core.postprocessing import add_page_numbers, add_watermark
from core.output_handler import save_output
import argparse

from core.converter import pil_to_cv


def process_document(
    input_path,
    output_path,
    apply_deskew=True,
    apply_autocrop=True,
    filter_name="custom",
    add_pagenum=True,
    watermark_text=None,
):
    pages = load_input(input_path)

    processed_pages = []
    for i, page in enumerate(pages):
        if apply_deskew:
            page = deskew_image(page)
        if apply_autocrop:
            page = auto_deskew(pil_to_cv(page))

        if filter_name == "custom":
            page = customfilter(pil_to_cv(page))
            page = cv_to_pil(page)
        # Add other filters here as needed

        processed_pages.append(page)

    # 4. Postprocessing
    if add_pagenum:
        processed_pages = add_page_numbers(processed_pages)
    if watermark_text:
        processed_pages = add_watermark(processed_pages, watermark_text)

    # 5. Export
    save_output(processed_pages, output_path)


def main():
    parser = argparse.ArgumentParser(description="OpenDocScan CLI tool")
    parser.add_argument(
        "-i", "--input", required=True, help="Input file or folder path (images or PDF)"
    )
    parser.add_argument(
        "-o", "--output", required=True, help="Output file path (image(s) or PDF)"
    )
    parser.add_argument("--no-deskew", action="store_true", help="Skip deskewing")
    parser.add_argument("--no-autocrop", action="store_true", help="Skip auto-cropping")
    parser.add_argument(
        "--filter",
        default="custom",
        help="Select filter: custom, enhance, brighten ...",
    )
    parser.add_argument(
        "--no-pagenum", action="store_true", help="Skip adding page numbers"
    )
    parser.add_argument("--watermark", type=str, help="Add watermark text")

    args = parser.parse_args()

    process_document(
        input_path=args.input,
        output_path=args.output,
        apply_deskew=not args.no_deskew,
        apply_autocrop=not args.no_autocrop,
        filter_name=args.filter,
        add_pagenum=not args.no_pagenum,
        watermark_text=args.watermark,
    )


if __name__ == "__main__":
    main()
