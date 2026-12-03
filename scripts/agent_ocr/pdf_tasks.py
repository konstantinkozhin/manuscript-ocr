"""Rasterize scanned PDF pages for review and export their corrected text layer."""
import argparse
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf as pdf
from PIL import Image

from review import check_source, font_file, from_coco, read_image, read_page, regions, require_page_review


def raster(args):
    with pdf.open(args.source) as doc:
        args.output.mkdir(parents=True, exist_ok=False)
        for index, page in enumerate(doc, 1):
            page.get_pixmap(dpi=args.dpi, colorspace=pdf.csRGB, alpha=False).save(
                args.output / f"{index:04}.png")
            if page.get_text().strip():
                print(f"Page {index} already contains text")


def overlay(target, data, font, path):
    page = from_coco(data)
    width, height = page.image_width, page.image_height
    ratio = target.rect.width / target.rect.height
    if abs(ratio * height - width) > 1 + ratio:
        raise ValueError("Page JSON and source have different aspect ratios")
    with pdf.open() as layer:
        canvas = layer.new_page(width=width, height=height)
        for row in regions(data):
            x, y, w, h = row["bbox"]
            value = row["manuscript"]["text"].strip()
            if w <= 0 or h <= 0 or len(value.splitlines()) != 1:
                raise ValueError(f"Need positioned single-line text at region {row['id']}")
            if any(not font.has_glyph(ord(c)) for c in value if not c.isspace()):
                raise ValueError(f"Choose --font covering region {row['id']}")
            # Fit the invisible selection rectangle to the OCR bounding box.
            size = h / (font.ascender - font.descender)
            origin = pdf.Point(x, y + font.ascender * size)
            scale = w / max(0.001, font.text_length(value, fontsize=size))
            # Encode word boundaries as spaces; extraction can merge adjacent boxes.
            text = value + " " if row["manuscript"]["type"] == "word" else value
            canvas.insert_text(origin, text, fontname="OCRFont", fontfile=path,
                               fontsize=size, render_mode=3, morph=(origin, pdf.Matrix(scale, 1)))
        if canvas.get_contents():
            rotation = target.rotation
            # Use the unrotated crop box for placement, then restore the displayed rotation.
            target.set_rotation(0)
            try:
                target.show_pdf_page(target.rect, layer, 0, rotate=rotation, keep_proportion=False)
            finally:
                target.set_rotation(rotation)


def export(args):
    images = args.images or []
    with pdf.open(args.source) if args.source else pdf.open() as doc:
        source_count = len(images) if images else len(doc)
        if source_count != len(args.pages):
            raise ValueError("Supply one Page JSON (or '-' to preserve a PDF page) per source page")
        if images and "-" in args.pages:
            raise ValueError("Supply Page JSON for each source image")
        if any(entry != "-" for entry in args.pages):
            path = font_file(args.font)
            font = pdf.Font(fontfile=path)
        for i, entry in enumerate(args.pages):
            if entry == "-":
                continue
            if args.require_review:
                record = require_page_review(entry)
                for issue in record["unresolved"]:
                    print(f"Page {i+1}, unresolved: {issue}")
            data = read_page(entry)
            if images:
                pixels = read_image(images[i])
                image = Image.fromarray(pixels)
                if (data["images"][0]["width"], data["images"][0]["height"]) != image.size:
                    raise ValueError(f"Image {i+1} dimensions differ from JSON")
                check_source(data, pixels)
                stream = io.BytesIO()
                image.save(stream, "PNG")
                page = doc.new_page(width=image.width, height=image.height)
                page.insert_image(page.rect, stream=stream.getvalue())
            else:
                page = doc[i]
                if page.get_text().strip() and i + 1 not in args.overlay_existing_text:
                    raise ValueError(f"Page {i+1} already contains text; use '-' to preserve it or "
                                     f"--overlay-existing-text {i+1} for OCR restricted to the scanned areas")
                if "review_source_sha256" in data:
                    raster = page.get_pixmap(dpi=args.dpi, colorspace=pdf.csRGB, alpha=False)
                    image = data["images"][0]
                    if (raster.width, raster.height) != (image["width"], image["height"]):
                        raise ValueError(f"Page {i+1} dimensions differ from JSON; check the raster DPI")
                    check_source(data, raster.samples)
            overlay(page, data, font, path)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as staging:
            temp = Path(staging) / "result.pdf"
            doc.save(temp, garbage=3, deflate=True)
            # Publish only the completed document, never overwrite the input or another run.
            os.link(temp, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("raster")
    render.add_argument("source")
    render.add_argument("output", type=Path)
    render.add_argument("--dpi", type=int, default=200)
    write = commands.add_parser("export")
    source = write.add_mutually_exclusive_group(required=True)
    source.add_argument("--source")
    source.add_argument("--images", nargs="+")
    write.add_argument("--pages", nargs="+", required=True)
    write.add_argument("--output", type=Path, required=True)
    write.add_argument("--font")
    write.add_argument("--require-review", action="store_true", help="Require recorded checks for every OCR page revision")
    write.add_argument("--dpi", type=int, default=200, help="DPI used to rasterize the source PDF")
    write.add_argument("--overlay-existing-text", type=int, nargs="+", default=[], metavar="PAGE",
                       help="Allow adding OCR to these one-based PDF pages with existing text")
    args = parser.parse_args()
    if args.command == "raster":
        raster(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
