"""Search and selection checks for the optional PDF exporter."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from manuscript.data import Page, TextRegion
from manuscript.utils.io import read_image


PDF_TASKS = Path(__file__).resolve().parents[2] / "scripts" / "agent_ocr" / "pdf_tasks.py"


def test_export_search_and_source_pairing_on_cropped_pdf(tmp_path):
    pdf = pytest.importorskip("pymupdf", reason="PDF export needs optional PyMuPDF")
    font = tmp_path / "test.otf"
    font.write_bytes(pdf.Font("tiro").buffer)
    source = tmp_path / "source.pdf"
    with pdf.open() as doc:
        for rotation in (90, 180, 270):
            page = doc.new_page(width=180, height=240)
            page.set_cropbox(pdf.Rect(30, 40, 130, 200))
            page.draw_rect(pdf.Rect(2, 2, 9, 9), fill=(rotation / 360, 0, 0))
            if rotation == 90:
                page.insert_text((25, 80), "Digital heading")
            page.set_rotation(rotation)
        doc.save(source)

    scans = tmp_path / "scans"
    subprocess.run([sys.executable, str(PDF_TASKS), "raster", source, scans, "--dpi", "72"], check=True)
    inputs = []
    for scan in sorted(scans.glob("*.png")):
        pixels = read_image(scan)
        height, width = pixels.shape[:2]
        tree = Page(image_width=width, image_height=height)
        for x, word in ((10, "Left"), (40, "right")):
            TextRegion(type="word", text=word, polygon=[
                (x, 10), (x + 30, 10), (x + 30, 20), (x, 20),
            ]).parent = tree
        data = tree.to_dict()
        data["review_source_sha256"] = hashlib.sha256(pixels).hexdigest()
        page_json = tmp_path / f"{scan.stem}.json"
        page_json.write_text(json.dumps(data), encoding="utf-8")
        inputs.append(page_json)

    command = [sys.executable, str(PDF_TASKS), "export", "--source", source, "--dpi", "72",
               "--font", font]
    output = tmp_path / "result.pdf"
    result = subprocess.run([*command, "--pages", *inputs, "--output", output],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Page 1 already contains text" in result.stderr
    assert not output.exists()
    command += ["--overlay-existing-text", "1"]
    subprocess.run([*command, "--pages", *inputs, "--output", output], check=True)
    with pdf.open(source) as original, pdf.open(output) as exported:
        assert exported[0].search_for("Digital heading")
        for before, after in zip(original, exported):
            assert before.get_pixmap().samples == after.get_pixmap().samples
            hits = after.search_for("Left right")
            assert hits
            first = after.search_for("Left")[0] * after.rotation_matrix
            assert tuple(first) == pytest.approx((10, 10, 40, 20), abs=0.5)

    wrong_output = tmp_path / "wrong.pdf"
    result = subprocess.run(
        [*command, "--pages", inputs[2], inputs[1], inputs[0], "--output", wrong_output],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Source image pixels differ" in result.stderr
    assert not wrong_output.exists()
