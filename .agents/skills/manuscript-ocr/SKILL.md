---
name: manuscript-ocr
description: Run the default Manuscript pipeline for raw OCR text or Page JSON from scanned images.
---

# manuscript-ocr

From the repository root, use the Python environment with this checkout installed:

```sh
env/bin/python scripts/agent_ocr/review.py ocr "IMAGE" ocr-results/JOB/raw
```

The default pipeline needs ONNX Runtime and cached model weights or access to download them. The model registry writes cache metadata even with cached weights. If the default cache is read-only, point `MANUSCRIPT_HOME` to a writable task directory populated with the existing registry and model bundles.

For raw OCR from a PDF, use the [raster command](../manuscript-searchable-pdf/SKILL.md#rasterize-a-pdf) first. Use one directory per page and keep the original page numbers. Return the requested raw output. The `page.json` is loadable with `Page.load()` and records the source pixel fingerprint. The `text.txt` comes from `Page.get_text()`. Use [manuscript](../manuscript/SKILL.md) when the user requests verification against the original.

For detection-only output or correction of polygons before OCR, use [manuscript-detection](../manuscript-detection/SKILL.md).
