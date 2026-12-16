# Dissemination Module Architecture Guide

This guide explains how `src/modules/dissemination/` works in plain English.
It uses the same **Clean Architecture** layers as the angiogenesis module and
talks to it only through `src/shared/`.

---

## 1. Folder Layers

```text
src/modules/dissemination/
├── domain/                      # Pure rules and math (numpy, scipy only)
│   ├── models.py                # PrimaryZone, DisseminatedFocus, DisseminationMetrics, DisseminationResult
│   ├── primary_zone_expander.py # PrimaryZoneExpander
│   ├── dissemination_calculator.py
│   └── crosstalk.py             # ChannelCrosstalkCorrector
├── application/
│   ├── dtos.py                  # Config, Request, Response, Metrics, ExportBundle
│   ├── interfaces/result_exporter.py
│   └── use_cases/analyze_dissemination.py
├── infrastructure/
│   ├── segmenters/dissemination_tumor_segmenter.py
│   └── exporters/               # CSV + QA PNG, UI layers, composite, null
├── presentation/cli.py          # knows ONLY the Use Case and DTOs
├── composition_root.py          # wires everything
└── __main__.py                  # python -m src.modules.dissemination
```

Shared pieces it uses: `TiffImageLoader`, `MonaiAnatomySegmenter` (Model 1),
`TumorSegmenterInterface`, `PreparedSpecimen`, `ImageSourceDTO`.

---

## 2. The Steps

`AnalyzeDisseminationUseCase` has two entry points:

- `execute(request)`: loads the image, runs Model 1, then the steps below.
- `execute_prepared(request, specimen)`: the steps below on a fish that is
  already loaded and segmented. `AnalyzeSpecimenUseCase` uses this so Model 1
  runs only once per fish.

1. **Primary zone** (`PrimaryZoneExpander`). The injected tumor often bulges a
   little past the yolk. So the yolk is grown by a size-adaptive margin and
   clipped to the fish:
   - `R_eq = sqrt(yolk_area_px / pi)`
   - `r = max(1, round(R_eq * 0.15))`
   - `primary_zone = dilate(yolk, disk(r)) & whole_fish_mask`
2. **Vessel bleed-through removal** (`ChannelCrosstalkCorrector`, only when a
   vessel channel exists). Bright vessels leave a weak copy in the tumor
   channel. On fish pixels where the vessel is bright, not saturated, and
   stronger than the tumor signal, `k` = 90th percentile of `tumor / vessel`
   (clipped to 0–1). Then `tumor = max(0, tumor - k * vessel)`. A real cancer
   cell on a vessel is much brighter than `k * vessel`, so it stays.
   Without this step the XePhIR MDA-MB231 stacks gave 470–620 "cells" (every
   vessel segment); with it they give 32–47, matching what is visible.
   When no vessel channel is given, the step cannot run: the result carries a
   warning (CSV, CLI summary, web UI), and the web UI also warns before the run
   when an unused channel is left unmapped.
3. **Tumor segmentation** (`DisseminationTumorSegmenter`). See section 4.
4. **The four metrics** (`DisseminationCalculator`). See section 3.
5. **Export**: `dissemination_metrics.csv` (one row per fish) and a 3-panel QA PNG.

---

## 3. The Four Locked Metrics

Pixels are split into:
- primary tumor = `tumor & primary_zone`
- disseminated = `tumor & ~primary_zone`, kept as 8-connected foci of at least
  `min_focus_px = 4` pixels

| # | Metric | Fields | Rule |
| :--- | :--- | :--- | :--- |
| 1 | Disseminated cell count | `disseminated_cell_count` | number of foci (a cluster counts once) |
| 2 | Dissemination status | `has_dissemination`, `dissemination_status` | `>= 10` foci → `"disseminated"`, else `"not_disseminated"` (the paper's rule) |
| 3 | Disseminated area and ratio | `disseminated_area_px`, `disseminated_to_primary_ratio` | `Area(Disseminated) / Area(Primary)`; `None` + warning when the primary tumor is 0 px |
| 4 | Mean and max distance | `mean_dissemination_distance_px`, `max_dissemination_distance_px` (+ `_um`) | Euclidean distance from the injection center (primary tumor centroid) to each focus centroid |

If the primary tumor is 0 px, distances are measured from the primary zone
centroid and a warning says so. `_um` fields are filled when `pixel_size_um` is set.

---

## 4. Small-Cell Tumor Segmenter

Disseminated cells in the trunk and tail are tiny (4–15 px). The segmenter
works on an 8-bit scale (16-bit and float inputs are scaled first):

1. Light Gaussian smoothing (σ = 0.6) so a 2×2 cell survives.
2. Fish statistics: `median`, `MAD × 1.4826`.
3. Guards against the bugs of the earlier prototype:
   - **MAD = 0**: the spread has a floor of 2 grey levels, and the high
     threshold never drops below an absolute noise floor of 25.
   - **Blank or constant image**: if the brightest fish pixel is less than 15
     grey levels above the median, the mask is empty.
4. Hysteresis: `high = max(25, median + 5·spread)`,
   `low = max(median + 3·spread, high / 2)`. A component is kept when it
   reaches `high` somewhere and has at least 4 px.

---

## 5. `DisseminationConfigDTO` (scientific rules only)

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `primary_zone_expansion_ratio` | 0.15 | yolk growth as a fraction of its equivalent radius |
| `clip_primary_zone_to_body` | True | keep the zone inside the fish |
| `min_focus_px` | 4 | smallest focus that counts |
| `dissemination_cell_threshold` | 10 | foci count for "disseminated" |
| `pixel_size_um` | None | µm per pixel for `_um` outputs |
| `correct_vessel_crosstalk` | True | remove vessel bleed-through when a vessel channel exists |

Segmenter knobs (σ, `high_k`, `low_k`, min object size) live in the adapter and
are set in `composition_root.py`.

---

## 6. Commands

```bash
# All XePhIR stacks
venv/bin/python -m src.modules.dissemination --input-dir shared/data/xephir --output-dir outputs/dissemination

# One stack with calibration
venv/bin/python -m src.modules.dissemination --stack shared/data/xephir/xephir_mdamb231_2dpi.tif \
    --pixel-size-um 2.2727 --output-dir outputs/dissemination

# Separate files (no vessel channel, so no bleed-through correction)
venv/bin/python -m src.modules.dissemination --brightfield-path bf.png --tumor-path red.png

# Both modules on the same fish
venv/bin/python main.py --input-dir shared/data/xephir --output-dir outputs/run1
```

---

## 7. Tests

- `tests/dissemination/test_domain.py`: primary zone radius and clipping, 9 vs 10
  threshold, 8-connectivity, min focus size, ratio and distance math, zero
  primary tumor, crosstalk estimate and removal.
- `tests/dissemination/test_dissemination_tumor_segmenter.py`: tiny tail cells,
  MAD = 0, constant and blank images, outside-fish pixels, 16-bit/float.
- `tests/dissemination/test_analyze_dissemination_use_case.py`: in-memory fakes,
  `execute` vs `execute_prepared`, config rules, CSV + QA PNG.
- `tests/dissemination/test_architecture_boundaries.py`: layer rules.
- `tests/test_analyze_specimen_use_case.py`: loader and Model 1 called exactly
  once for both modules, mode selection, healthy control, summary CSV.
