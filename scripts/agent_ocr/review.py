"""Repository OCR and review commands. Run from the checkout root."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
from manuscript.data.tree import COCO_SCHEMA, from_coco, geometry_fields, recognition_candidates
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


def review_record_path(page):
    return Path(page).with_suffix(".review.json")


def record_checks(args):
    page = Path(args.page)
    read_page(page)
    notes = {key: getattr(args, key).strip() for key in ("detection", "order", "text")}
    if not all(notes.values()):
        raise ValueError("Describe the detection, order and text checks for this page")
    record = {"page_sha256": hashlib.sha256(page.read_bytes()).hexdigest(),
              "checks": notes, "unresolved": args.unresolved}
    with review_record_path(page).open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)


def require_page_review(page):
    path = review_record_path(page)
    if not path.is_file():
        raise ValueError(f"Missing page review: {path}")
    record = read_json(path)
    if record.get("page_sha256") != hashlib.sha256(Path(page).read_bytes()).hexdigest():
        raise ValueError(f"Review belongs to a different revision: {page}")
    for field in ("detection", "order", "text"):
        if not record.get("checks", {}).get(field, "").strip():
            raise ValueError(f"Missing {field} check for {page}")
    return record


def save_revision(directory, data, changes=None, coverage=None):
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
        if coverage is not None:
            coverage.save(dest / "coverage.png")
        dest.rename(directory)


def recognize(args):
    from manuscript import Pipeline
    pixels = read_image(args.image)
    options = {"recognizer": None} if args.command == "detect" else {}
    settings = {}
    if args.score_thresh is not None:
        if not 0 <= args.score_thresh <= 1:
            raise ValueError("score threshold must be between 0 and 1")
        settings["score_thresh"] = args.score_thresh
    if args.target_size is not None:
        if args.target_size <= 0:
            raise ValueError("target size must be positive")
        settings["target_size"] = args.target_size
    if args.detector_weights:
        settings["weights"] = args.detector_weights
    if args.detector or settings:
        from manuscript.detectors import EAST, YOLO
        detector_class = EAST if args.detector == "east" else YOLO
        options["detector"] = detector_class(**settings)
    pipeline = Pipeline(**options)
    page = pipeline.predict(pixels)["page"]
    page.file_name = args.image.name
    data = page.to_dict()
    data["review_source_sha256"] = image_digest(pixels)
    coverage = None
    if args.command == "detect":
        coverage = coverage_image(Image.fromarray(pixels), data)
    save_revision(args.output, data, coverage=coverage)


def recognize_page(args):
    from manuscript.recognizers import TRBA
    data = read_page(args.page)
    page = from_coco(data)
    pixels = read_image(args.image)
    check_source(data, pixels)
    if pixels.shape[:2] != (page.image_height, page.image_width):
        raise ValueError("Image dimensions differ from the Page")
    for row, node in annotation_nodes(data, page):
        if row.get("review_empty_container"):
            node.polygon = None
        if row.get("review_geometry_changed") and hasattr(node, "text"):
            node.text = None
    model = TRBA(weights="trba_lite_g2", recognition_levels=["word", "line"])
    result = model.predict(page, image=pixels)
    # A new COCO export would renumber IDs. Copy readings onto the input rows
    # in the sibling order used by from_coco, including after manual reordering.
    for row, child in annotation_nodes(data, result):
        if hasattr(child, "text"):
            row["manuscript"].update(text=child.text, recognition_confidence=child.recognition_confidence)
            row.pop("review_geometry_changed", None)
    save_revision(args.output, data)


def annotation_nodes(data, page):
    children = {}
    for row in data["annotations"]:
        children.setdefault(row["parent_id"], []).append(row)

    def visit(parent, node):
        rows = children.get(parent, [])
        if len(rows) != len(node.children):
            raise ValueError("Unexpected change in the reviewed page tree")
        for row, child in zip(rows, node.children):
            yield row, child
            yield from visit(row["id"], child)

    yield from visit(None, page)


def coverage_image(original, data, show_ids=False):
    # Use the same deepest positioned word/line regions as the recognizer.
    # Include occupied regions when auditing an already transcribed revision.
    page = from_coco(data)
    for row, node in annotation_nodes(data, page):
        if row.get("review_empty_container"):
            node.polygon = None
        if hasattr(node, "text"):
            node.text = None
    result = original.copy()
    draw = ImageDraw.Draw(result, "RGBA")
    candidates = recognition_candidates(page, levels=("word", "line"))
    for node in candidates:
        draw.polygon(node.polygon, fill=(37, 125, 212, 80))
    if show_ids:
        labels = {id(node) for node in candidates}
        font = ImageFont.truetype(font_file(), max(10, min(20, original.width // 100)))
        for row, node in annotation_nodes(data, page):
            if id(node) in labels:
                draw.text(node.polygon[0], str(row["id"]), font=font, fill="navy",
                          stroke_width=1, stroke_fill="white")
    return result


def insert_region(data, by_id, change, geometry_only=False):
    kind = change["insert"]
    parent = change["parent"]
    previous = change["after_id"]
    value = None if geometry_only else change["text"]
    if kind not in ("word", "line", "block") or (not geometry_only and (not isinstance(value, str) or not value.strip())):
        raise ValueError("Insert a word, line or block with nonempty text")
    records = data["annotations"]
    geometry = patch_geometry(data, change)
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
    region_id = max(max(by_id, default=0), data.get("review_last_removed_id", 0)) + 1
    row = {"id": region_id, "image_id": data["images"][0]["id"], "category_id": category_id,
           "parent_id": parent, **geometry,
           "manuscript": {"type": kind, "text": value}}
    visible_before = {row["id"] for row in regions(data)}
    records.insert(slot, row)
    visible_after = {row["id"] for row in regions(data)}
    if (not geometry_only and region_id not in visible_after) or not visible_before <= visible_after:
        raise ValueError("Insertion would be hidden or would replace existing text. Choose a sibling position "
                         "or explicitly replace the parent text with child regions.")
    if parent is not None:
        by_id[parent].pop("review_empty_container", None)
    by_id[region_id] = row
    change["id"] = region_id


def patch_geometry(data, change):
    image = data["images"][0]
    if "box" in change:
        left, top, right, bottom = change["box"]
        if left >= right or top >= bottom:
            raise ValueError("Expected an ordered box")
        points = [(left, top), (right, top), (right, bottom), (left, bottom)]
    else:
        points = change["polygon"]
    if len(points) < 4 or any(not (0 <= x <= image["width"] and 0 <= y <= image["height"])
                              for x, y in points):
        raise ValueError("Expected a polygon inside the original image")
    geometry = geometry_fields(points)
    if not geometry["area"]:
        raise ValueError("Expected a polygon with positive area")
    return geometry


def edit_geometry(data, by_id, change):
    row = by_id[change["id"]]
    if row["segmentation"] != change["before"]:
        raise ValueError(f"Stale geometry at region {row['id']}")
    if change.get("reject") is True:
        if any(r["parent_id"] == row["id"] for r in data["annotations"]):
            raise ValueError("Reject leaf detections individually to preserve their children")
        data["annotations"].remove(row)
        data["review_last_removed_id"] = max(row["id"], data.get("review_last_removed_id", 0))
        parent = row["parent_id"]
        if parent is not None and not any(r["parent_id"] == parent for r in data["annotations"]):
            by_id[parent]["review_empty_container"] = True
        del by_id[row["id"]]
        return
    row.update(patch_geometry(data, change))
    if row["manuscript"].get("text"):
        row["review_geometry_changed"] = True
    row["manuscript"]["detection_confidence"] = None
    if "recognition_confidence" in row["manuscript"]:
        row["manuscript"]["recognition_confidence"] = None


def edits(args):
    data = read_page(args.page)
    records = data["annotations"]
    by_id = {row["id"]: row for row in records}
    changes = read_json(args.patch)
    if not isinstance(changes, list) or not changes:
        raise ValueError("Expected a nonempty array of changes")
    for change in changes:
        if args.command == "geometry":
            if "insert" in change:
                insert_region(data, by_id, change, geometry_only=True)
            else:
                edit_geometry(data, by_id, change)
            continue
        if args.command == "text" and "insert" in change:
            insert_region(data, by_id, change)
            continue
        before, after = change["before"], change["after"]
        if args.command == "text":
            fields = by_id[change["id"]]["manuscript"]
            if "text" not in fields or fields["text"] != before or not isinstance(after, str):
                raise ValueError(f"Invalid or stale text edit: {change}")
            fields.update(text=after, recognition_confidence=None)
            by_id[change["id"]].pop("review_geometry_changed", None)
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
    if args.command == "coverage":
        result = coverage_image(original, data, args.ids)
    elif args.command == "crop":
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
        result = Image.new("RGB", (w * 3 + 16, h), "white")
        result.paste(original)
        offset = 2 * (w + 8)
        result.paste(coverage_image(original, data), (offset, 0))
        draw = ImageDraw.Draw(result)
        draw.rectangle((w, 0, w+7, h), fill="#435366")
        label = ImageFont.truetype(font, max(9, min(20, w // 100)))
        draw.rectangle((offset-8, 0, offset-1, h), fill="#435366")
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
            draw.text((w+8+x, max(0, y-label.size)), f'{position} #{row["id"]}', font=label,
                      fill="#07546a", stroke_width=1, stroke_fill="white")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        result.save(stream, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    checked = commands.add_parser("record-checks")
    checked.add_argument("page", type=Path)
    for field in ("detection", "order", "text"):
        checked.add_argument("--" + field, required=True)
    checked.add_argument("--unresolved", action="append", default=[])
    checked.set_defaults(run=record_checks)
    for name in ("ocr", "detect"):
        cmd = commands.add_parser(name)
        cmd.add_argument("image", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--detector", choices=("yolo", "east"))
        cmd.add_argument("--score-thresh", type=float, help="Minimum detector score")
        cmd.add_argument("--target-size", type=int, help="Detector input size in pixels")
        cmd.add_argument("--detector-weights", help="Preset or local detector weights")
        cmd.set_defaults(run=recognize)
    for name in ("recognize", "coverage", "overview", "crop", "order", "text", "geometry"):
        cmd = commands.add_parser(name)
        cmd.add_argument("page", type=Path, help="Manuscript Page.save() JSON")
        if name == "recognize":
            cmd.add_argument("image", type=Path)
            cmd.set_defaults(run=recognize_page)
        if name in ("order", "text", "geometry"):
            cmd.add_argument("patch", type=Path)
            cmd.set_defaults(run=edits)
        if name in ("overview", "coverage", "crop"):
            cmd.add_argument("image", type=Path)
            cmd.set_defaults(run=audit)
        cmd.add_argument("output", type=Path, help="New revision directory or audit PNG")
        if name == "coverage":
            cmd.add_argument("--ids", action="store_true")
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
