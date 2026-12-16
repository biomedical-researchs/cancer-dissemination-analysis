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
| Angiogenesis (4 metrics, masks, skeleton, sprout tips, contact) | Python: `AnalyzeAngiogenesisUseCase` (Model 1 + Sato + vessel_metrics), the same code as the CLI |
| Dissemination | Browser preview (approximate) until the dissemination module lands on `main` |

Each run is saved under `outputs/web/runs/<run_id>/` (CSV row, 3-panel QA PNG,
and one PNG per mask layer). Only the last 40 runs are kept.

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
| POST | `/api/angiogenesis/analyze` | `{sample_id, channels:{brightfield, vasculature, tumor}, config:{...AnalysisConfigDTO}}` or `{upload:{id, channels:[dataURL...]}, ...}` |
| GET | `/api/runs/<run_id>/<file>` | saved layers, CSV, QA PNG |
