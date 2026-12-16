# ZebraLab Vision Web UI

A local web page for running the analyses on one fish and inspecting every
mask as a layer on top of the microscope image.

## Start

```bash
venv/bin/python -m src.presentation.web          # http://127.0.0.1:8770
venv/bin/python -m src.presentation.web --port 9000 --device cpu
```

Open the address in a browser. The sample list comes from
`shared/data/xephir/*.tif` (channel order `[Brightfield, Vasculature, Tumor]`).

## What runs where

| Part | Engine |
| :--- | :--- |
| Angiogenesis (4 metrics, masks, skeleton, sprout tips, contact) | Python: `AnalyzeAngiogenesisUseCase` (Model 1 + Sato + vessel_metrics) |
| Dissemination (4 metrics, primary zone, foci, distances) | Python: `AnalyzeDisseminationUseCase` |
| Paired fish analysis | Python: `AnalyzeSpecimenUseCase`, one Model 1 pass for both modules |

All numbers come from the Python pipeline; without the engine the UI shows a
notice instead of approximate values.

Each run is saved under `outputs/web/runs/<run_id>/` (module CSVs, QA PNGs,
`specimen_summary.csv`, and one PNG per mask layer). Only the last 40 runs are kept.

## Dissemination parameters in the UI

| UI control | `DisseminationConfigDTO` field | Default |
| :--- | :--- | :--- |
| Primer bölge marjı | `primary_zone_expansion_ratio` | 0.15 |
| Min. odak alanı | `min_focus_px` | 4 |
| Yayılım eşiği | `dissemination_cell_threshold` | 10 |
| Damar sızıntısını düzelt | `correct_vessel_crosstalk` | on (only with a vessel channel) |
| Piksel kalibrasyonu | `pixel_size_um` (sent to both modules) | none |
| (fixed) | `clip_primary_zone_to_body` | true |

## Angiogenesis parameters in the UI

Only the parameters that map to the project's four angiogenesis metrics are
exposed. Everything else uses the validated `AnalysisConfigDTO` defaults.

| UI control | `AnalysisConfigDTO` field | Default | Used by |
| :--- | :--- | :--- | :--- |
| Karın ROI genişletme | `yolk_expansion_ratio` | 0.25 | ROI for metrics 1–3 |
| Temas payı | `contact_margin_px` | 2 | Metric 4 |
| Tümöre yönelen filiz: açı | `tumor_direction_angle_deg` | 60 | Metric 3 (hidden without tumor) |
| Tümöre yönelen filiz: mesafe | `max_tumor_sprout_distance_px` | 60 | Metric 3 (hidden without tumor) |
| Piksel kalibrasyonu | `pixel_size_um` | none | Metric 2 in µm |
| (fixed) | `clip_roi_to_body` | true | keeps background out of the ROI |
| (fixed) | `border_exclusion_px` | 2 | cut vessel ends are not sprouts |

There is no browser-side angiogenesis estimate: without the Python engine the
angiogenesis screen shows a notice instead of numbers. Uploaded images are sent
at full resolution.

## Verifying that the UI matches the CLI

```bash
venv/bin/python -m pytest tests/test_web_matches_cli.py -v
```

Runs the real pipeline both ways on every stack in `shared/data/xephir` and
checks identical metrics and areas, identical CSV rows, mask layers that match
the reported areas, channel previews equal to the raw TIF channels,
deterministic repeat runs, non-default parameters and healthy-control mode.
Needs torch, monai and the Model 1 checkpoint (skipped otherwise).

## Layers

| Name | Source |
| :--- | :--- |
| `body`, `yolk` | Model 1 anatomy masks |
| `roi` | Yolk mask expanded by `yolk_expansion_ratio`, clipped to the body |
| `vessels_roi`, `vessels_whole` | Tubular vessel segmentation |
| `skeleton` | 1-px vessel centerline |
| `tumor_roi`, `tumor_whole` | Adaptive tumor segmentation |
| `contact` | Tumor pixels touching vessels (`contact_margin_px`) |
| `points.json` | Branch points, sprout tips, tumor-directed tips (`[row, col]`) |

## Architecture

- `src/presentation/web/server.py`: HTTP only (standard library).
- `src/presentation/web/app.py`: wiring; builds the Use Case through
  `build_analyze_angiogenesis_use_case(export_ui_layers=True)`.
- `infrastructure/exporters/ui_layer_exporter.py`: saves the masks the Use Case
  already passes to the exporter at step 7. The Use Case is unchanged.
- `ExportArtifactsDTO.layer_paths`: new optional field (empty for CLI runs).

## API

| Method | Path | Notes |
| :--- | :--- | :--- |
| GET | `/api/health` | engine status |
| GET | `/api/samples` | sample list with channel PNG URLs |
| GET | `/api/samples/<id>/channels/<i>.png` | one channel, 8-bit |
| POST | `/api/analyze` | `{sample_id \| upload, mode: both\|angiogenesis\|dissemination, channels, pixel_size_um, angiogenesis:{...AnalysisConfigDTO}, dissemination:{...DisseminationConfigDTO}}` |
| POST | `/api/angiogenesis/analyze` | `{sample_id, channels:{brightfield, vasculature, tumor}, config:{...AnalysisConfigDTO}}` or `{upload:{id, channels:[dataURL...]}, ...}` |
| GET | `/api/runs/<run_id>/<file>` | saved layers, CSV, QA PNG |
