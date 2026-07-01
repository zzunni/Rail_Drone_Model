# Step 1 Dataset Ingestion

Step 1 adds lightweight tools to inspect downloaded segmentation datasets and
generate mask overlay previews. It does not train models, convert masks to
bounding boxes, or implement the LATRack centerline tracker.

## Expected Datasets

- `data/raw/erdc_rail_line_coco/`
  - COCO segmentation
  - expected splits: `train/`, `valid/`, optionally `test/`
  - expected annotation file per split: `_annotations.coco.json`
- `data/raw/railway_seg_v2_masks/`
  - semantic segmentation images and masks
  - expected splits: `train/`, `valid/`, optionally `test/`
  - expected image/mask layouts include `images/` plus `masks/` or direct files
    under each split
- `data/raw/track_and_human_coco/`
  - COCO segmentation
  - expected splits: `train/`, `valid/`, optionally `test/`
  - expected annotation file per split: `_annotations.coco.json`

Missing datasets or missing `test` splits are allowed. The scripts should warn
and continue.

## Commands

Run these commands from the project root:

```bash
python scripts/inspect_datasets.py
python scripts/preview_coco_masks.py
python scripts/preview_semantic_masks.py
```

## Outputs

- COCO overlay previews:
  - `outputs/images/coco_preview/erdc_rail_line_coco/{split}/`
  - `outputs/images/coco_preview/track_and_human_coco/{split}/`
- Semantic overlay previews:
  - `outputs/images/semantic_preview/railway_seg_v2_masks/{split}/`

## Success Criteria

Success means the inspection script reports dataset counts and category names,
and the preview scripts save readable overlay images with green segmentation
masks. ERDC rail-line COCO previews should show rail-line polygon masks over the
original images. Railway-Seg V2 and Track and Human previews should be produced
when those datasets are present.
