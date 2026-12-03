---
name: manuscript
description: Review scanned documents one page at a time and correct Manuscript OCR against the originals. Run OCR first if needed and deliver reviewed TXT, Page JSON, or a searchable PDF.
---

# manuscript

Work from the repository root with the Python environment containing this checkout. Keep one directory per source page and fresh directories for revisions. Keep the original page order.

## Stage 1. Detect and review geometry

Follow [manuscript-detection](../manuscript-detection/SKILL.md) one page at a time. Record each original image and its selected geometry revision. For PDF input, [rasterize it](../manuscript-searchable-pdf/SKILL.md#rasterize-a-pdf) first. For existing Page JSON, start by inspecting its coverage. Complete detection review for the requested pages before recognition. When the user asks only for geometry or wants to review it personally first, deliver the requested JSON and overlays at this point.

## Stage 2. Recognize and verify text

1. For each page, recognize its selected geometry with the command below, then finish text and order review before proceeding to the next page. If starting from an existing transcription, keep confirmed text and check any edited regions against the updated crops. A previous PDF or a directory name does not establish review of the current revision.

   ```sh
   env/bin/python scripts/agent_ocr/review.py recognize "CORRECTED_PAGE" "IMAGE" ocr-results/JOB/01/recognized
   ```

2. Inspect the [side-by-side overview](../manuscript-page-audit/SKILL.md) for each page. Check columns, margins, line boundaries, reading order, and transcription. Open [original-resolution crops](../manuscript-crop-audit/SKILL.md) where the overview leaves the reading or layout uncertain.
3. Use the library output as the baseline. Preserve correctly detected words, IDs, polygons and hierarchy throughout review. Correct each confirmed error at the smallest affected region. Keep a readable line transcription as a reference while applying word-level edits to a word-level page. Apply confirmed [order corrections](../manuscript-fix-order/SKILL.md) and [text corrections](../manuscript-fix-text/SKILL.md) to the latest revision. Add readable omitted words or lines with their position and pixel box. If a correction needs a structural change the commands cannot represent, include the confirmed reading in a requested TXT where possible and record its page and coordinates for the unresolved Page JSON or PDF.
4. Check the revised `text.txt` against the scan and inspect a fresh overview after layout or order changes. Before opening the next scan, record what you actually checked on this page. Include specific regions or passages and any unresolved gaps. A spot check leaves the remainder unresolved. Use the record command below on the final revision, including pages that needed no edits. Identify uncertain readings and unresolved omissions by page and region or coordinates. Describe any deliverable that still has unresolved issues as partially verified.

```sh
env/bin/python scripts/agent_ocr/review.py record-checks "PAGE" --detection "Observed coverage and geometry" --order "Observed reading order" --text "Passages checked against the scan" --unresolved "Location and issue"
```

Replace the example notes with page-specific observations. Omit `--unresolved` when the whole page has been checked and no issues remain. A changed revision needs a fresh record. Deliver the revisions corresponding to all requested pages. For a reviewed PDF use the repository exporter with `--require-review`; include unresolved items in the handoff. If the user explicitly requests a partial result, name every page still awaiting review.
