# OpenDocScan

OpenDocScan is a simple, command-line document scanning and enhancement tool written in Python. It is designed to process scanned images or PDFs and apply basic preprocessing, thresholding, and watermarking.
x

## Current Features
- **Input Loading**: Supports loading single images, multi-page PDFs, or folders of images.
- **Preprocessing (Incomplete/Buggy)**: 
  - Basic deskewing using Hough Line Transform.
  - Auto-cropping using contour detection/convex hull.
- **Filters**: Custom adaptive thresholding filter using a Wolf-Jolion method.
- **Post-processing**: Dynamic page numbering and watermarking.
- **Export**: Exports processed pages to a compiled PDF or individual image files.

## Known Limitations & Issues
- **Auto-cropping Bugs**: The contour detection frequently fails or crashes if proper mesh intersections are not found.
- **No Orientation Detection**: It does not automatically rotate upside-down or landscape pages.
- **Dewarping Limits**: 3D book/curve dewarping is not implemented; only simple 2D perspective transforms are supported.


## Usage
To run the scanning pipeline:

```bash
python src/main.py -i <input_path> -o <output_path> [options]
```

### Options:
- `-i`, `--input`: Path to input file or folder (Required)
- `-o`, `--output`: Path to output file/folder (Required)
- `--no-deskew`: Skip Hough-based deskewing
- `--no-autocrop`: Skip auto-cropping
- `--filter <name>`: Filter selection (currently defaults to `custom`)
- `--no-pagenum`: Skip adding page numbers
- `--watermark <text>`: Text overlay to add as a watermark
