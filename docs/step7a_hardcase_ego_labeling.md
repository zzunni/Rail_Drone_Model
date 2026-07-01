# Step 7A Hard-Case Mining and Ego-Track Labeling

Step 7A creates a data-centric improvement pipeline for LATRack failure cases.
It does not train a model and does not implement anomaly detection.

## Why Hard-Case Mining Is Needed

Binary rail segmentation is not enough in complex railway scenes. Multi-track,
station, platform, branch, curve, bridge, and occlusion scenes may have an
acceptable rail mask while the selected navigation centerline follows the wrong
track, jumps, or becomes zig-zag.

Hard-case mining helps answer:

- which images fail
- why they fail
- which scene types cause failures
- whether the failure is segmentation, candidate extraction, ego-track
  selection, temporal tracking, or visualization
- which images need ego-track annotation

## Key Concepts

- Rail mask: all predicted or annotated rail-like pixels.
- Track candidate: one possible centerline extracted from the mask.
- Ego-track: the rail corridor the drone should follow.
- Selected centerline: the current algorithm's chosen navigation line.

## Scene Tags

```text
single_track, parallel_tracks, station_platform, switch_turnout, crossing,
tight_curve, s_curve, bridge, tunnel_or_shadow, low_light, fog_or_rain,
occlusion, urban_background, vegetation_background, unknown_scene
```

## Failure Tags

```text
mask_missing, mask_fragmented, mask_oversegmented, wrong_track_selected,
centerline_zigzag, centerline_off_center, track_switch, candidate_missing,
platform_confusion, branch_confusion, prediction_noise, visualization_only,
unknown_failure
```

Severity:

```text
0 = ok
1 = minor
2 = moderate
3 = severe
```

## Folder Structure

```text
data/hard_cases/
images/
overlays/
masks/
manifests/hard_cases_manifest.csv
labels/ego_track_labels_template.json
README.md
```

## Mine Hard Cases

```bash
python scripts/mine_hard_cases_from_outputs.py \
  --outputs outputs/images/end_to_end_predicted/railseg_yolo_v1_single_gpu \
  --source data/raw/track_and_human_coco/valid \
  --out data/hard_cases \
  --copy-originals \
  --copy-overlays
```

You can add default tags during mining:

```bash
python scripts/mine_hard_cases_from_outputs.py \
  --outputs outputs/images/end_to_end_predicted/railseg_yolo_v1_single_gpu \
  --source data/raw/track_and_human_coco/valid \
  --out data/hard_cases \
  --copy-originals \
  --copy-overlays \
  --tag station_platform wrong_track_selected
```

## Create Ego Label Template

```bash
python scripts/create_ego_label_template.py \
  --manifest data/hard_cases/manifests/hard_cases_manifest.csv \
  --out data/hard_cases/labels/ego_track_labels_template.json
```

The JSON stores pixel coordinates:

```json
{
  "ego_centerline": [[320, 620], [330, 560], [345, 500]],
  "ego_corridor": [[250, 640], [390, 640], [370, 500], [280, 500]]
}
```

At least one of `ego_centerline` or `ego_corridor` should be filled for a
completed label.

## Validate Labels

```bash
python scripts/validate_ego_labels.py \
  --labels data/hard_cases/labels/ego_track_labels_template.json
```

## Preview Labels

```bash
python scripts/preview_ego_labels.py \
  --labels data/hard_cases/labels/ego_track_labels_template.json \
  --out outputs/images/ego_label_preview
```

To preview empty entries too:

```bash
python scripts/preview_ego_labels.py \
  --labels data/hard_cases/labels/ego_track_labels_template.json \
  --out outputs/images/ego_label_preview \
  --include-empty
```

## Next Step

Step 7B should convert ego labels into supervised fine-tuning data. Possible
targets include ego corridor segmentation, ego centerline heatmap regression,
ego-vs-other-track segmentation, and candidate scoring supervision.
