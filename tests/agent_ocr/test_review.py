"""The repository review tools must keep region IDs usable across revisions."""
import json
from pathlib import Path
import subprocess
import sys

from manuscript.data import Page, TextRegion


REVIEW = Path(__file__).resolve().parents[2] / "scripts" / "agent_ocr" / "review.py"


def test_reorder_then_edit_by_original_id(tmp_path):
    original = Page(image_width=40, image_height=20)
    for text in ("конец", "начало"):
        word = TextRegion(type="word", text=text)
        word.parent = original
    source = tmp_path / "source.json"
    original.save(source)

    def revise(command, page, patch, name):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps([patch]), encoding="utf-8")
        dest = tmp_path / name
        subprocess.run([sys.executable, str(REVIEW), command, page, path, dest], check=True)
        return dest / "page.json"

    reordered = revise("order", source, {"parent": None, "before": [1, 2], "after": [2, 1]}, "order")
    edited = revise("text", reordered, {"id": 1, "before": "конец", "after": "конецъ"}, "text")
    assert Page.load(edited).get_text() == "начало конецъ"
    assert (edited.parent / "text.txt").read_text(encoding="utf-8") == "начало конецъ"
    assert Page.load(source).get_text() == "конец начало"


def test_insert_omitted_line_keeps_existing_ids_and_source(tmp_path):
    original = Page(image_width=90, image_height=80)
    for value in ("Начало", "Конец"):
        TextRegion(type="line", text=value).parent = original
    source = tmp_path / "page.json"
    data = original.to_dict()
    data["review_source_sha256"] = "source fingerprint"
    source.write_text(json.dumps(data), encoding="utf-8")
    patch = tmp_path / "patch.json"
    patch.write_text(json.dumps([{
        "insert": "line", "parent": None, "after_id": 1,
        "box": [5, 20, 70, 30], "text": "Пропущенная строка",
    }]), encoding="utf-8")

    dest = tmp_path / "revision"
    subprocess.run([sys.executable, str(REVIEW), "text", source, patch, dest], check=True)
    revised = json.loads((dest / "page.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in revised["annotations"]] == [1, 3, 2]
    assert revised["review_source_sha256"] == data["review_source_sha256"]
    assert (dest / "text.txt").read_text(encoding="utf-8") == "Начало\nПропущенная строка\nКонец"
    assert Page.load(dest / "page.json").children[1].polygon[0] == (5, 20)
    assert json.loads((dest / "changes.json").read_text(encoding="utf-8"))[0]["id"] == 3


def test_geometry_revision_and_detection_panel(tmp_path):
    from PIL import Image

    page = Page(image_width=80, image_height=60)
    for text in ("word", ""):
        TextRegion(type="word", text=text, polygon=[
            (10, 10), (30, 10), (30, 25), (10, 25),
        ]).parent = page
    source = tmp_path / "page.json"
    page.save(source)
    before = page.to_dict()["annotations"][0]["segmentation"]
    patch = tmp_path / "patch.json"
    polygon = [[8, 10], [33, 8], [35, 26], [9, 28]]
    patch.write_text(json.dumps([
        {"id": 1, "before": before, "polygon": polygon},
        {"id": 2, "before": before, "reject": True},
    ]))
    dest = tmp_path / "rev"
    subprocess.run([sys.executable, str(REVIEW), "geometry", source, patch, dest], check=True)
    result = Page.load(dest / "page.json")
    assert len(result.children) == 1
    assert result.children[0].polygon == [tuple(point) for point in polygon]
    assert result.get_text() == "word"

    scan = tmp_path / "scan.png"
    Image.new("RGB", (80, 60), "white").save(scan)
    output = tmp_path / "overview.png"
    subprocess.run([sys.executable, str(REVIEW), "overview", dest / "page.json", scan, output], check=True)
    with Image.open(output) as overview:
        assert overview.size == (256, 60)
        assert overview.crop((0, 0, 80, 60)).getextrema() == ((255, 255),) * 3
        assert overview.getpixel((176 + 35, 26)) != (255, 255, 255)


def test_recorded_checks_belong_to_exact_revision(tmp_path, monkeypatch):
    import pytest
    monkeypatch.syspath_prepend(str(REVIEW.parent))
    import review

    page = tmp_path / "page.json"
    Page(image_width=30, image_height=20).save(page)
    with pytest.raises(ValueError, match="Missing page review"):
        review.require_page_review(page)
    subprocess.run([sys.executable, str(REVIEW), "record-checks", page, "--detection", "Empty scan",
                    "--order", "No blocks", "--text", "No visible writing"], check=True)
    assert review.require_page_review(page)["unresolved"] == []
    Page(image_width=60, image_height=20).save(page)
    with pytest.raises(ValueError, match="different revision"):
        review.require_page_review(page)


def test_detection_insert_is_visible_before_recognition(tmp_path):
    from PIL import Image

    page = tmp_path / "page.json"
    Page(image_width=40, image_height=30).save(page)
    patch = tmp_path / "patch.json"
    patch.write_text(json.dumps([{"insert": "word", "parent": None, "after_id": None,
                                  "polygon": [[4, 5], [29, 3], [30, 18], [5, 20]]}]))
    dst = tmp_path / "revision"
    subprocess.run([sys.executable, str(REVIEW), "geometry", page, patch, dst], check=True)
    assert Page.load(dst / "page.json").children[0].text is None
    scan = tmp_path / "scan.png"
    Image.new("RGB", (40, 30), "white").save(scan)
    png = tmp_path / "coverage.png"
    subprocess.run([sys.executable, str(REVIEW), "coverage", dst / "page.json", scan, png], check=True)
    with Image.open(png) as im:
        assert im.size == (40, 30)
        red, green, blue = im.getpixel((10, 10))
        assert 0 < red < green < blue
        assert im.getpixel((0, 0)) == (255, 255, 255)
