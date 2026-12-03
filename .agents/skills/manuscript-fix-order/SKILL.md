---
name: manuscript-fix-order
description: Correct the reading order of blocks, lines, or words in a Manuscript page tree using the original scan.
---

# manuscript-fix-order

Check the order against the original using the [overview](../manuscript-page-audit/SKILL.md) or a [crop](../manuscript-crop-audit/SKILL.md) at the relevant scale. In `annotations`, find the shared `parent_id` and list all its direct children in their current order. Use `null` for the page root. Table cells follow their grid coordinates (`row`, `column`). A cell in the wrong grid position needs a table layout correction.

Write a JSON patch under `ocr-results/JOB/`. Include every child of the selected parent in both arrays, for example:

```json
[{"parent":null,"before":[1,4,8],"after":[4,1,8]}]
```

Apply the patch from the repository root:

```sh
env/bin/python scripts/agent_ocr/review.py order "PAGE" "PATCH" ocr-results/JOB/rev-1
```

Generate and inspect the updated overview and check `text.txt`. Region IDs persist across revisions. This operation reorders siblings. If a region needs splitting or moving to another block, report the layout issue.
