---
name: manuscript-searchable-pdf
description: Export ready Manuscript Page JSON as a searchable PDF alongside its original PDF or scans. Also rasterize PDF pages for Manuscript OCR.
---

# manuscript-searchable-pdf

Work from the repository root. Use the Python environment with this checkout installed. If PyMuPDF is missing, use that interpreter to run `python -m pip install -r scripts/agent_ocr/requirements-pdf.txt`.

## Rasterize a PDF

```sh
env/bin/python scripts/agent_ocr/pdf_tasks.py raster "SOURCE.pdf" ocr-results/JOB/images
```

Keep each numbered PNG paired with its source page and latest Page JSON. The raster command reports pages with existing text. Decide whether to preserve those pages or OCR just their scanned regions before reviewing them. For raw recognition pass the PNGs to [manuscript-ocr](../manuscript-ocr/SKILL.md). Follow [manuscript](../manuscript/SKILL.md) when the user requests review.

## Export the text layer

For a PDF requested with visual review, add `--require-review`. The exporter checks the recorded detection, order and transcription observations against each exact OCR revision. Use [manuscript](../manuscript/SKILL.md) to complete missing reviews before export.

```sh
env/bin/python scripts/agent_ocr/pdf_tasks.py export --source "SOURCE.pdf" --pages "PAGE1.json" "PAGE2.json" --output ocr-results/JOB/result.pdf
```

For PDF input, supply one entry per page, using `-` to preserve a page's current content and text. Use the same `--dpi` as rasterization when it differs from 200. On a page with both existing text and scanned writing, include only the scanned writing in its Page JSON and pass its one-based page number to `--overlay-existing-text`. For image inputs, replace `--source` with `--images "IMAGE1" "IMAGE2"` and put the JSON files in the same order.

Each exported text region needs a pixel box and single-line text. Use [text corrections](../manuscript-fix-text/SKILL.md) to replace regions lacking usable geometry or to supply positioned lines for a multiline region. Use `--font` if the default font lacks the document's characters. Newly generated JSON includes a source pixel fingerprint that the exporter checks. For earlier JSON, confirm the image-to-JSON pairing explicitly.

Open the result and check the appearance of the pages. Search for phrases spanning separate word regions and verify that selections land on the corresponding writing. Include corrected passages and representative cropped, rotated, or slanted text in the check.
