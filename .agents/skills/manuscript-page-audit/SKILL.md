---
name: manuscript-page-audit
description: Compare a full scan with its OCR text rendered at the detected positions to find omissions, merged regions, and reading-order errors.
---

# manuscript-page-audit

From the repository root, render the current `manuscript-coco-v1` Page JSON alongside its original scan. For older polygon COCO that `Page.load()` accepts, create a native copy with `Page.load(source).save(destination)` and take region IDs from that copy. Use `--font PATH.ttf` when the default font lacks the script's characters.

```sh
env/bin/python scripts/agent_ocr/review.py overview "PAGE" "IMAGE" ocr-results/JOB/overview.png
```

Read the panels left to right: clean scan, positioned OCR with reading position and ID, and scan with translucent blue recognition polygons. For a standalone coverage image or numbered polygons follow [manuscript-detection](../manuscript-detection/SKILL.md). Inspect margins, clipped strokes, duplicate regions and blank areas. Confirm candidates with [original-resolution crops](../manuscript-crop-audit/SKILL.md).

To adjust a region, copy its exact segmentation into the patch's `before` field. Supply a box in left/top/right/bottom order or a polygon of at least four points in original-image coordinates. To reject a confirmed false leaf detection use `"reject":true` instead of the box.

```json
[{"id":13,"before":[[10,20,50,20,50,40,10,40]],"box":[8,18,55,43]}]
```

```sh
env/bin/python scripts/agent_ocr/review.py geometry "PAGE" "PATCH" ocr-results/JOB/rev-geometry
```

Inspect the updated overview, crop and text. Editing geometry preserves the stored reading. Rejecting a last child may expose parent text. Check parent outlines separately.

For repeated errors, compare an [alternative detector](../manuscript-detection/SKILL.md) on this page. Match regions by position and reading, since IDs belong to each run. Copy selected candidate polygons onto current IDs. Use geometry insertion during detection. During text review, [text insertion](../manuscript-fix-text/SKILL.md) can add a verified reading together with its region. Keep ambiguous candidates out and record their coordinates.
