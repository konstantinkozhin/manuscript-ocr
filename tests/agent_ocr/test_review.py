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
