---
name: manuscript-page-audit
description: Compare a full scan with its OCR text rendered at the detected positions to find omissions, merged regions, and reading-order errors.
---

# manuscript-page-audit

From the repository root, render the current `manuscript-coco-v1` Page JSON alongside its original scan. For older polygon COCO that `Page.load()` accepts, create a native copy with `Page.load(source).save(destination)` and take region IDs from that copy. Use `--font PATH.ttf` when the default font lacks the script's characters.

```sh
env/bin/python scripts/agent_ocr/review.py overview "PAGE" "IMAGE" ocr-results/JOB/overview.png
```

Open the PNG. The labels mark the regions that supply the output text. The left label is the region ID, and the right label is its reading position followed by `#` and that ID. Check line and block structure using `type` and `parent_id` in the Page JSON. Inspect margins and gaps for omissions. Record discrepancies by ID or original-image coordinates. The command prints IDs for output text without geometry. Use [manuscript-crop-audit](../manuscript-crop-audit/SKILL.md) to inspect details at full resolution.
