---
name: manuscript-fix-text
description: Correct OCR text or add omitted regions in Manuscript Page JSON using readings confirmed against the original scan.
---

# manuscript-fix-text

Confirm the reading against the original. Use a [crop](../manuscript-crop-audit/SKILL.md) for a known region or the [overview](../manuscript-page-audit/SKILL.md) for page-wide review. Edit the latest revision and the node that supplies the output text. Descendant text takes precedence. If removing the last readable descendant would expose obsolete parent text, clear or correct the parent in the same patch. Preserve the original spelling and flag uncertain readings separately.

Write an array of edits under `ocr-results/JOB/`. Set `before` to the current value, including `null` if the stored value is null.

```json
[{"id":13,"before":"teh","after":"the"}]
```

To add a readable omission, specify its parent, preceding sibling, and original pixel box in left, top, right, bottom order. Use `null` for a root parent or the first sibling position. Choose `word`, `line`, or `block` to match adjacent regions. If a parent currently supplies the text, place the new region beside it or explicitly clear the parent text and supply the complete replacement as children.

```json
[{"insert":"line","parent":null,"after_id":13,"box":[61,180,340,205],"text":"Transcribed line"}]
```

Apply the patch from the repository root:

```sh
env/bin/python scripts/agent_ocr/review.py text "PAGE" "PATCH" ocr-results/JOB/rev-2
```

Check revised passages and their neighbors in `text.txt` against the scan. New region IDs are recorded in `changes.json`. Inspect a fresh overview after adding regions.
