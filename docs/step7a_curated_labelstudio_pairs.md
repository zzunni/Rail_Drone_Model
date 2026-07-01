# Step 7A-Curated: Label Studio Original-Overlay Pairs

Manually reviewed hard cases are more useful than a noisy automatic shortlist:
they concentrate labeling effort on failures that matter to LATRack, including
wrong-track selection, implausible geometry, low-light instability, and mask or
centerline failures.

Each case pairs the clean original image with its prediction overlay. Draw
labels on the original image because overlay graphics, masks, centerlines, and
debug text alter the image pixels. The overlay is reference material only.

## Build the Curated Dataset

Run from the project root in PowerShell:

```powershell
python scripts/build_labelstudio_pairs_from_curated_hardcases.py `
  --curated-root "C:\Users\USER\Desktop\hard_case" `
  --out data/labelstudio/curated_hardcases `
  --hardcase-out data/hard_cases `
  --backup-existing-hardcases `
  --copy-media `
  --use-local-files-url
```

The backup option renames an existing `data/hard_cases` folder to a timestamped
`data/hard_cases_backup_YYYYMMDD_HHMMSS` folder before creating the curated
replacement. Unmatched overlays are recorded in
`data/labelstudio/curated_hardcases/unmatched_overlays.csv`.

## Start Label Studio

```powershell
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="C:\Users\USER\Desktop\Rail_Drone_Model\data\labelstudio\curated_hardcases\media"
label-studio
```

Create a project, use `configs/labelstudio_hardcase_review.xml` as the labeling
config, and import:

```text
data/labelstudio/curated_hardcases/hardcase_tasks.json
```

For each task:

1. Mark the review status.
2. Select or verify scene and failure tags.
3. Set severity.
4. Draw the `ego_corridor` polygon on the original image.
5. Use the prediction overlay only as a reference.
6. Add notes when the intended track is ambiguous.

The task metadata includes a recommended label type. Label Studio uses polygon
annotation for the ego corridor; centerline-oriented cases can still be marked
and exported for a later centerline conversion workflow.

## Outputs

```text
data/hard_cases/images/
data/hard_cases/overlays/
data/hard_cases/manifests/curated_hard_cases_manifest.csv
data/hard_cases/labels/ego_track_labels_curated_template.json
data/labelstudio/curated_hardcases/media/
data/labelstudio/curated_hardcases/pairs/
data/labelstudio/curated_hardcases/hardcase_tasks.json
data/labelstudio/curated_hardcases/hardcase_mapping.csv
data/labelstudio/curated_hardcases/unmatched_overlays.csv
```

## Next Step

Export the completed Label Studio project as JSON, ingest the annotations, and
use the reviewed ego-track supervision for Step 7B fine-tuning.
