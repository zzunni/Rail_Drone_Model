# Step 2 Centerline Extraction

Step 2 converts segmentation masks into binary rail masks, extracts centerline
candidates, and saves visual previews. Step 2.5 added navigation-aware ranking:
the primary track is usually the rail pair or corridor whose bottom anchor is
closest to image bottom-center. Step 2.6 improves ERDC rail-line scenes with a
row-anchor adjacent rail-pair tracker.

This step does not train a model, perform temporal tracking, or run anomaly
detection.

## Why It Matters

LATRack will later preserve the identity of the currently followed track over
time. In multi-track scenes, a raw mask can produce many plausible lines, but
navigation cares most about the track the camera is aligned with. Step 2.5
therefore favors candidates that:

- reach the lower image region,
- are close to bottom-center,
- are mostly forward rather than horizontal,
- are smooth rather than zig-zag,
- come from rail-pair midlines or corridor edges,
- have reasonable, stable rail-pair width.

## Extraction Modes

- `erdc` / `rail_lines`: for thin rail-line masks. It samples row anchors,
  extracts rail centers per row, creates only adjacent rail-pair states, selects
  the lower-image pair closest to bottom-center, tracks that pair upward, and
  returns row-anchor midlines. It falls back to component/pair extraction only
  when row-anchor extraction fails.
- `track_human`: for wide rail-track COCO masks. It uses corridor-oriented
  extraction and excludes person/human categories before centerline extraction.
- `semantic`: for semantic masks. It starts with corridor extraction, then also
  tries component/pair candidates for separated rail or track regions.
- `corridor`: uses only corridor extraction.
- `auto`: runs all extraction methods and ranks the result.

## Commands

Run from the project root:

```bash
python scripts/preview_centerlines_from_coco.py
python scripts/preview_centerlines_from_semantic.py
```

## Outputs

Centerline previews are saved under:

```text
outputs/images/centerline_preview/coco/
outputs/images/centerline_preview/semantic/
```

Expected dataset-specific folders include:

```text
outputs/images/centerline_preview/coco/erdc_rail_line_coco/{split}/
outputs/images/centerline_preview/coco/track_and_human_coco/{split}/
outputs/images/centerline_preview/semantic/railway_seg_v2_masks/{split}/
```

## Success Criteria

- ERDC rail-line images should show at most a few candidates, with row-anchor
  rail-pair midlines preferred over individual rail components.
- In multi-track ERDC scenes, the top candidate should favor the rail pair
  closest to image bottom-center.
- Component lines should not become primary when a valid row-anchor rail-pair
  midline exists.
- Track and Human previews should show 1 to 3 centerlines through rail-track
  corridor masks, without person/human masks affecting the result.
- Railway-Seg V2 previews should show 1 to 3 corridor-like centerlines close to
  the visible rail or track region.
- The best candidate is labeled `primary`; alternatives are limited to keep the
  visualization readable.

## Known Limitations

- Fragmented masks may still produce short or imperfect alternatives.
- Branch cases can generate multiple reasonable candidates.
- Some ERDC frames may produce zero candidates when row-anchor and fallback
  extraction would otherwise create misleading horizontal or zig-zag lines.
- Semantic masks may produce corridor-like centerlines rather than exact
  geometric rail-pair centers.

These limitations are useful for Step 3, where temporal track-identity
preservation will select among candidates over time.
