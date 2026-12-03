"""Repository OCR and review commands. Run from the checkout root."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
from manuscript.data.tree import COCO_SCHEMA, from_coco, geometry_fields
from manuscript.utils.io import read_image


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_page(path):
    data = read_json(path)
    if data.get("manuscript_schema") != COCO_SCHEMA:
        raise ValueError(f"Expected {COCO_SCHEMA} JSON. Save a native copy with Page.load(...).save(...) "
                         "before recording region IDs.")
    return data


def image_digest(pixels):
    return hashlib.sha256(pixels).hexdigest()


def check_source(data, pixels):
    expected = data.get("review_source_sha256")
    if expected is not None and expected != image_digest(pixels):
        raise ValueError("Source image pixels differ from the image used for OCR")


def save_revision(directory, data, changes=None):
    page = from_coco(data)
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise ValueError(f"Choose a fresh revision directory: {directory}")
    with TemporaryDirectory(dir=directory.parent) as staging:
        dest = Path(staging) / "revision"
        dest.mkdir()
        files = {"page.json": data}
        if changes is not None:
            files["changes.json"] = changes
        for name, value in files.items():
            (dest / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        (dest / "text.txt").write_text(page.get_text(), encoding="utf-8")
        dest.rename(directory)


def recognize(args):
    from manuscript import Pipeline
    pixels = read_image(args.image)
    page = Pipeline().predict(pixels)["page"]
    page.file_name = args.image.name
    data = page.to_dict()
    data["review_source_sha256"] = image_digest(pixels)
    save_revision(args.output, data)


def insert_region(data, by_id, change):
    kind = change["insert"]
    parent = change["parent"]
    previous = change["after_id"]
    value = change["text"]
    if kind not in ("word", "line", "block") or not isinstance(value, str) or not value.strip():
        raise ValueError("Insert a word, line or block with nonempty text")
    records = data["annotations"]
    image = data["images"][0]
    box = change["box"]
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("Expected four integer pixel coordinates in box")
    left, top, right, bottom = box
    if not (0 <= left < right <= image["width"] and 0 <= top < bottom <= image["height"]):
        raise ValueError("Inserted region must be inside the image")
    if parent is not None and parent not in by_id:
        raise ValueError(f"Unknown parent: {parent}")
    slots = [i for i, row in enumerate(records) if row["parent_id"] == parent]
    if previous is None:
        slot = slots[0] if slots else len(records)
    else:
        slot = next((i + 1 for i in slots if records[i]["id"] == previous), None)
        if slot is None:
            raise ValueError(f"Region {previous} is not a sibling under parent {parent}")
    categories = data["categories"]
    category_id = next((row["id"] for row in categories if row["name"] == kind), None)
    if category_id is None:
        category_id = max((row["id"] for row in categories), default=0) + 1
        categories.append({"id": category_id, "name": kind})
    region_id = max(by_id, default=0) + 1
    polygon = [(left, top), (right, top), (right, bottom), (left, bottom)]
    row = {"id": region_id, "image_id": image["id"], "category_id": category_id,
           "parent_id": parent, **geometry_fields(polygon),
           "manuscript": {"type": kind, "text": value}}
    visible_before = {row["id"] for row in regions(data)}
    records.insert(slot, row)
    visible_after = {row["id"] for row in regions(data)}
    if region_id not in visible_after or not visible_before <= visible_after:
        raise ValueError("Insertion would be hidden or would replace existing text. Choose a sibling position "
                         "or explicitly replace the parent text with child regions.")
    by_id[region_id] = row
    change["id"] = region_id


def edits(args):
    data = read_page(args.page)
    records = data["annotations"]
    by_id = {row["id"]: row for row in records}
    changes = read_json(args.patch)
    if not isinstance(changes, list) or not changes:
        raise ValueError("Expected a nonempty array of changes")
    for change in changes:
        if args.command == "text" and "insert" in change:
            insert_region(data, by_id, change)
            continue
        before, after = change["before"], change["after"]
        if args.command == "text":
            fields = by_id[change["id"]]["manuscript"]
            if "text" not in fields or fields["text"] != before or not isinstance(after, str):
                raise ValueError(f"Invalid or stale text edit: {change}")
            fields.update(text=after, recognition_confidence=None)
        else:
            parent = change["parent"]
            if parent is not None and parent not in by_id:
                raise ValueError(f"Unknown parent: {parent}")
            slots = [i for i, row in enumerate(records) if row["parent_id"] == parent]
            current = [records[i]["id"] for i in slots]
            if current != before or sorted(current) != sorted(after):
                raise ValueError(f"Expected a permutation of current siblings: {current}")
            if parent is not None and by_id[parent]["manuscript"]["type"] == "table":
                cells = {aid for aid in current if by_id[aid]["manuscript"]["type"] == "cell"}
                if [aid for aid in current if aid in cells] != [aid for aid in after if aid in cells]:
                    raise ValueError("Table cell order is controlled by row and column")
            for slot, aid in zip(slots, after):
                records[slot] = by_id[aid]
    save_revision(args.output, data, changes)


def regions(data):
    """Yield visible text in reading order, using descendant text first like Page.get_text."""
    children = {}
    for row in data["annotations"]:
        children.setdefault(row["parent_id"], []).append(row)

    def visit(row):
        nested = children.get(row["id"], [])
        if row["manuscript"]["type"] == "table" and any(r["manuscript"]["type"] == "cell" for r in nested):
            nested = sorted((r for r in nested if r["manuscript"]["type"] == "cell"),
                            key=lambda r: (r["manuscript"]["row"], r["manuscript"]["column"]))
        found = [leaf for child in nested for leaf in visit(child)]
        if found:
            return found
        if (row["manuscript"].get("text") or "").strip():
            return [row]
        return []

    return [leaf for row in children.get(None, []) for leaf in visit(row)]


def font_file(custom=None):
    for name in (custom,) if custom else ("DejaVuSans.ttf", "Arial.ttf",
                                          "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, 16).path
        except OSError:
            continue
    raise ValueError("Supply a Unicode TrueType font with --font")


def bounds(row):
    x, y, w, h = row["bbox"]
    if w <= 0 or h <= 0:
        raise ValueError(f"Region {row['id']} has no usable geometry")
    return (math.floor(x), math.floor(y), math.ceil(x + w), math.ceil(y + h))


def audit(args):
    data = read_page(args.page)
    page = from_coco(data)
    pixels = read_image(args.image)
    check_source(data, pixels)
    original = Image.fromarray(pixels)
    if original.size != (page.image_width, page.image_height):
        raise ValueError("Image dimensions differ from the Page")
    if args.command == "crop":
        if args.region is None:
            box = args.box
        else:
            rows = {row["id"]: row for row in data["annotations"]}
            box = bounds(rows[args.region])
        left, top, right, bottom = box
        if args.padding < 0 or left >= right or top >= bottom:
            raise ValueError("Expected an ordered box and nonnegative padding")
        p = args.padding
        box = (max(left-p, 0), max(top-p, 0), min(right+p, original.width), min(bottom+p, original.height))
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Crop outside image")
        result = original.crop(box)
    else:
        font = font_file(args.font)
        w, h = original.size
        result = Image.new("RGB", (w * 2 + 8, h), "white")
        result.paste(original)
        draw = ImageDraw.Draw(result)
        draw.rectangle((w, 0, w+7, h), fill="#435366")
        label = ImageFont.truetype(font, max(9, min(20, w // 100)))
        for position, row in enumerate(regions(data), 1):
            if not row["segmentation"]:
                print(f"Missing geometry: {row['id']}")
                continue
            x, y, right, bottom = bounds(row)
            value = row["manuscript"]["text"].strip()
            size = max(1, bottom-y)
            face = ImageFont.truetype(font, size)
            width = face.getbbox(value)[2]
            size = max(1, int(size * min(0.85, (right-x) / max(1, width))))
            face = ImageFont.truetype(font, size)
            draw.text((w+8+x, y), value, font=face, fill="black", anchor="lt")
            draw.line(row["segmentation"][0] + row["segmentation"][0][:2], fill="#327d91")
            for offset, caption in ((0, str(row["id"])), (w+8, f'{position} #{row["id"]}')):
                draw.text((offset+x, max(0, y-label.size)), caption, font=label,
                          fill="#07546a", stroke_width=1, stroke_fill="white")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        result.save(stream, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ocr = commands.add_parser("ocr")
    ocr.add_argument("image", type=Path)
    ocr.set_defaults(run=recognize)
    for name in ("ocr", "overview", "crop", "order", "text"):
        cmd = ocr if name == "ocr" else commands.add_parser(name)
        if name != "ocr":
            cmd.add_argument("page", type=Path, help="Manuscript Page.save() JSON")
        if name in ("order", "text"):
            cmd.add_argument("patch", type=Path)
            cmd.set_defaults(run=edits)
        if name in ("overview", "crop"):
            cmd.add_argument("image", type=Path)
            cmd.set_defaults(run=audit)
        cmd.add_argument("output", type=Path, help="New revision directory or audit PNG")
        if name == "overview":
            cmd.add_argument("--font")
        if name == "crop":
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument("--id", dest="region", type=int)
            group.add_argument("--box", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
            cmd.add_argument("--padding", type=int, default=12)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
