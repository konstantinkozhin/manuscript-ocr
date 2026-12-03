---
name: manuscript
description: Verify and correct a Manuscript transcription against the original scans. Run OCR first if needed and deliver reviewed TXT, Page JSON, or a searchable PDF.
---

# manuscript

Work from the repository root with the Python environment that has this checkout installed (usually `env/bin/python`). Use one job under `ocr-results/JOB/`, a directory per input page, and a fresh directory per revision. For raw OCR or export from ready Page JSON, go directly to [manuscript-ocr](../manuscript-ocr/SKILL.md) or [manuscript-searchable-pdf](../manuscript-searchable-pdf/SKILL.md).

1. Record each original page number, source image, and current Page JSON together. Start from existing OCR when supplied. Otherwise run [manuscript-ocr](../manuscript-ocr/SKILL.md) on each image. For PDF input, first use its linked raster command. Preserve page numbering throughout.
2. Inspect the [side-by-side overview](../manuscript-page-audit/SKILL.md) for each page. Check columns, margins, line boundaries, reading order, and transcription. Open [original-resolution crops](../manuscript-crop-audit/SKILL.md) where the overview leaves the reading or layout uncertain.
3. Apply confirmed [order corrections](../manuscript-fix-order/SKILL.md) and [text corrections](../manuscript-fix-text/SKILL.md) to the latest revision. Add readable omitted words or lines with their position and pixel box. If a correction needs a structural change the commands cannot represent, include the confirmed reading in a requested TXT where possible and record its page and coordinates for the unresolved Page JSON or PDF.
4. Check the revised `text.txt` against the scan and inspect a fresh overview after layout or order changes. Return the requested deliverable from the latest revision, or follow the linked PDF export and search checks. Identify uncertain readings and unresolved omissions by page and region or coordinates. Describe any deliverable that still has unresolved issues as partially verified.
