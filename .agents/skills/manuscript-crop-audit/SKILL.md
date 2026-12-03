---
name: manuscript-crop-audit
description: Inspect a scan at its original resolution by region ID or pixel coordinates, with padding for adjacent characters and lines.
---

# manuscript-crop-audit

From the repository root, crop a word, line, or block using its ID in the current Page JSON:

```sh
env/bin/python scripts/agent_ocr/review.py crop "PAGE" "IMAGE" ocr-results/JOB/crop.png --id 13 --padding 24
```

To inspect a gap or another arbitrary area, keep the Page JSON argument and replace `--id 13` with `--box LEFT TOP RIGHT BOTTOM`. Coordinates are in original-image pixels from the top left.

Open the PNG and compare the reading with the region and its descendants in the Page JSON. Increase padding and use a fresh output filename if a stroke is cut off. Report the reading, its ID or coordinates, and any uncertainty.
