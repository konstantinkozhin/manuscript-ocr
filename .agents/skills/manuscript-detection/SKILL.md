---
name: manuscript-detection
description: Detect and review text regions on scans before OCR. Use for attached images, scan files or folders, and archives of scans. Return Manuscript Page JSON and blue polygon overlays for visual review.
---

# manuscript-detection

## Prepare the scans

Work from the repository root. Use the original attachment or the image at the supplied path at its available resolution. For a folder, collect the scans requested by the user. For an archive, list its contents and extract the requested scan files into a fresh job directory, keeping their relative paths. Use the requested page order when supplied. Otherwise, use natural filename order for folder and archive inputs. Keep a mapping from each source filename or document page to its result directory.

Pass single-page images directly to detection. For a PDF, use the raster step in [manuscript-searchable-pdf](../manuscript-searchable-pdf/SKILL.md). Split other multipage image formats into one image per page when needed. Use the same page image for detection, crops, geometry coordinates and the final overlay. Ask for a readable copy when an input cannot be opened, and process the available pages.

## Detect and review

Start with the default detector and layout for each page.

```sh
env/bin/python scripts/agent_ocr/review.py detect "IMAGE" ocr-results/JOB/01/detected
```

Open `coverage.png` next to the original. Inspect the entire page in reading order, including margins and the bottom edge. The blue fill marks the actual recognition polygons. A parent block or line containing words does not fill the gaps between them. If a full-page view is too small, inspect overlapping bands. Use [source-resolution crops](../manuscript-crop-audit/SKILL.md) to check suspicious gaps. For faint writing, use a contrast-enhanced copy for inspection and confirm the markings against the original.

Prioritize clearly missed text. Split a merged region when separate words are clearly visible, and fix a clip or crossing when it hides writing or captures a neighboring line. Preserve sound polygons, IDs and reading order. Follow the user's instructions for punctuation, insertions, crossed-out writing and clipped words. Mark uncertain cases for review.

Try another pass when misses or false detections recur. Use `detect --detector east` or `detect --detector yolo --detector-weights PRESET`, or change one setting at a time in a fresh directory. Try a lower `--score-thresh` for recurring faint text misses, a higher one for recurring noise, or a larger `--target-size` for small writing when supported. Compare the same area in the original and both overlays. Use one revision as the base and adopt only changes supported by the scan. Check for duplicate regions where candidates overlap.

For a region ID map, render `coverage PAGE IMAGE ids.png --ids` with the same script. Apply a [geometry patch](../manuscript-page-audit/SKILL.md) to the latest JSON. Adjust existing regions on their IDs and reject confirmed false detections. Add a missed region with a patch such as `[{"insert":"word","parent":7,"after_id":13,"box":[61,180,112,205]}]`. A polygon takes pixel-coordinate pairs in perimeter order. Choose the parent and preceding sibling from the current page.

## Verify and deliver

After edits, regenerate the overlay from the exact JSON being delivered.

```sh
env/bin/python scripts/agent_ocr/review.py coverage "CORRECTED_PAGE" "IMAGE" ocr-results/JOB/01/corrected/coverage.png
```

Inspect the final overlay. Finish after checking the whole page, correcting clear omissions and marking unresolved areas by source page and pixel coordinates in the image used for detection. For detection-only work, return the requested Page JSON, overlay or both for each page. If the user wants to review the overlays before OCR, stop at this step for feedback. For a full transcription, pass the corrected JSON to recognition in [manuscript](../manuscript/SKILL.md).
