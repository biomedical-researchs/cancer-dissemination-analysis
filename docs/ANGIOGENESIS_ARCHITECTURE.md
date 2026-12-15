# Angiogenesis Module Architecture Guide

This guide explains how the `src/modules/angiogenesis/` module works in plain English.
Every file follows **Clean Architecture** (also called **Ports and Adapters**) so the
scientific rules stay simple, easy to read, and easy to test.

---

## 1. Folder Layers and Dependency Direction

```text
src/modules/angiogenesis/
├── domain/                 # Pure biological rules and math (innermost core)
│   ├── models.py
│   ├── roi_expander.py
│   └── tumor_contact.py
├── application/            # Workflow steps, DTOs, and abstract interfaces
│   ├── dtos.py
│   ├── interfaces/         # Named "interfaces" (never "ports")
│   │   ├── image_loader.py
│   │   ├── anatomy_segmenter.py
│   │   ├── vessel_segmenter.py
│   │   ├── tumor_segmenter.py
│   │   ├── vessel_metric_engine.py
│   │   └── result_exporter.py
│   └── use_cases/
│       └── analyze_angiogenesis.py
├── infrastructure/         # Real libraries (PyTorch, MONAI, OpenCV, vessel_metrics)
│   ├── loaders/tiff_image_loader.py
│   ├── segmenters/
│   │   ├── monai_anatomy_segmenter.py
│   │   ├── tubular_vessel_segmenter.py
│   │   └── adaptive_tumor_segmenter.py
│   ├── metrics/vessel_metrics_adapter.py
│   └── exporters/
│       ├── csv_overlay_exporter.py
│       └── null_exporter.py
├── presentation/           # Command-line UI (knows ONLY Use Case + DTOs)
│   └── cli.py
└── composition_root.py     # Single place that connects everything together
```

### How Dependencies Point Inward

Dependencies only point **inward** toward `domain/`:

1. **`domain/`** knows nothing about files, PyTorch, MONAI, OpenCV, Matplotlib, or `vessel_metrics`. It uses only standard Python, `numpy`, and `scipy.ndimage`.
2. **`application/`** coordinates the 7 workflow steps. It imports only from `domain/` and standard Python. External tools are represented as abstract interfaces inside `application/interfaces/`.
3. **`infrastructure/`** implements those interfaces using real libraries (`tifffile`, `torch`, `monai`, `cv2`, `scikit-image`, `matplotlib`, and `mcgarrysd/vessel_metrics`). Implementation-specific tuning knobs (such as Sato/Meijering filter choice, CLAHE clip limit, minimum speckle size, pinhole area, and skeleton pruning length) live inside each adapter's `__init__`, never inside `AnalysisConfigDTO`.
4. **`presentation/`** (`cli.py`) parses command-line flags and prints results. It imports **only** `AnalyzeAngiogenesisUseCase` and DTOs from `application/` — never `interfaces/` or `infrastructure/`.
5. **`composition_root.py`** is the single startup file that creates the concrete `infrastructure/` adapters, injects them into `AnalyzeAngiogenesisUseCase`, and hands the ready Use Case to `cli.py`.

---

## 2. Every DTO (`application/dtos.py`)

DTOs (Data Transfer Objects) are simple, read-only data containers that move data across layer boundaries:

- **`ImageSourceDTO`**: Tells the loader where the images live. Supports either a single multi-channel `.tif` stack (`stack_path` + channel numbers) or separate 2D files (`brightfield_path`, `vasculature_path`, optional `tumor_path`). Setting `tumor_channel=None` switches to **healthy-control mode**.
- **`AnalysisConfigDTO`**: Holds **only** algorithm-agnostic scientific rules:
  - `yolk_expansion_ratio = 0.25`: Expand the yolk mask by 25% of its equivalent circle radius.
  - `clip_roi_to_body = True`: Keep the expanded ROI inside the fish body.
  - `pixel_size_um = None`: Optional physical pixel size in micrometers.
  - `border_exclusion_px = 2`: Ignore cut vessel ends within 2 pixels of the ROI border.
  - `tumor_direction_angle_deg = 60.0`: Maximum growth angle (`<= 60°`) toward the tumor.
  - `max_tumor_sprout_distance_px = 60.0`: Maximum distance (`<= 60` px, must be `> 0`) from a sprout tip to the nearest tumor pixel.
  - `contact_margin_px = 2`: Contact distance in pixels around ROI blood vessels when measuring tumor contact.
- **`AnalyzeAngiogenesisRequest`**: Top-level input passed into `AnalyzeAngiogenesisUseCase.execute(...)` (`fish_id`, `image_source`, `config`, `output_dir`).
- **`AngiogenesisMetricsDTO`**: Holds the 4 core quantitative output metrics.
- **`ExportArtifactsDTO`**: Holds the saved file paths (`csv_path`, `overlay_png_path`), or `None` for memory-only runs.
- **`AnalysisExportBundleDTO`**: Internal bundle passed to the exporter at the end of a run so it can save the CSV row and draw the 3-panel QA overlay PNG.
- **`AnalyzeAngiogenesisResponse`**: Final summary returned to the CLI or UI (`fish_id`, `has_tumor_channel`, mask areas, `metrics`, `warnings`, `artifacts`).

---

## 3. Every Interface (`application/interfaces/`)

Each interface defines one clear job:

| Interface | Concrete Adapter in `infrastructure/` | Why It Exists |
| :--- | :--- | :--- |
| `ImageLoaderInterface` | `TiffImageLoader` | Reads `(C, H, W)` TIFF stacks or separate 2D files into aligned 2D arrays. |
| `AnatomySegmenterInterface` | `MonaiAnatomySegmenter` | Runs local Model 1 (`shared/models/model1_best.pt`) with `(256, 1024)` letterbox, `p1–p99` scaling, and 2x flip TTA to find `body_mask` and `yolk_mask`. |
| `VesselSegmenterInterface` | `TubularVesselSegmenter` | Takes `(vasculature, whole_fish_mask)`, runs CLAHE + tubular ridge enhancement inside the fish, removes tiny speckles, and fills small internal pinholes (`<= 25` px) so thick vessels do not produce fake skeleton loops. |
| `TumorSegmenterInterface` | `AdaptiveTumorSegmenter` | Takes `(tumor, whole_fish_mask)` and segments bright cancer cells inside the fish while ignoring the 8-bit background noise floor. |
| `VesselMetricEngineInterface` | `VesselMetricsAdapter` | Wraps `mcgarrysd/vessel_metrics` (`vessel_density_roi`, `skeletonize_vm`, `network_length`, `branchpoint_density_roi`, `find_endpoints`) so Domain never depends on it. |
| `ResultExporterInterface` | `CsvOverlayExporter` / `NullExporter` | Saves `angiogenesis_metrics.csv` and `<fish_id>_qa_overlay.png`, or does nothing during memory-only runs. |

---

## 4. ROI Expansion and the 4 Core Metrics

### How the Angiogenesis ROI Is Built (`YolkRoiExpander`)

New tumor-driven vessels sprout across the yolk sac boundary. To capture them cleanly across small and large larvae:

1. Compute equivalent yolk circle radius:
   `R_eq = sqrt(yolk_area_px / pi)`
2. Compute expansion radius (default `yolk_expansion_ratio = 0.25`):
   `r = max(1, round(R_eq * yolk_expansion_ratio))`
3. Expand `yolk_mask` outward with a circle of radius `r`, then clip to `whole_fish_mask` (`dilate(yolk_mask, r) & whole_fish_mask`).

### The 4 Core Metrics

1. **Metric 1 — Vessel Density (`vessel_density`)**
   - **Formula:** `Area(Vessel_ROI) / Area(ROI)`
   - **Range:** `[0.0, 1.0]` (fraction of the ROI covered by blood vessels, making healthy vs. tumor-bearing fish directly comparable).

2. **Metric 2 — Total Vessel Length (`total_vessel_length_px`, optional `total_vessel_length_um`)**
   - **Formula:** Total length of the 1-pixel vessel centerline skeleton inside the ROI (`length_um = length_px * pixel_size_um` when `pixel_size_um` is provided).
   - **Why it helps:** Newly sprouting vessels are thin; centerline length captures long thin sprouts even when their pixel area is small.

3. **Metric 3 — New Sprouts and Branching Count**
   - **`branch_point_count`**: Number of vessel junctions inside the ROI (from `vessel_metrics`).
   - **`sprout_endpoint_count`**: Number of free vessel tips inside the ROI, excluding tips within `border_exclusion_px` (default `2` px) of the ROI border so cut main vessels are not miscounted as new sprouts.
   - **`tumor_directed_sprout_count`**: Number of valid sprout tips that sit within `max_tumor_sprout_distance_px` (default `<= 60` px) of the nearest tumor pixel **and** whose local growth direction points toward the tumor within `tumor_direction_angle_deg` (default `<= 60°`). Distant vessel tips far away from the tumor are ignored (`None` for healthy control fish).

4. **Metric 4 — Tumor–Vessel Contact Ratio (`tumor_vessel_contact_ratio`)**
   - **Formula:** `Area(Tumor_ROI ∩ dilate(Vessel_ROI, contact_margin_px)) / Area(Tumor_ROI)` (default `contact_margin_px = 2` px).
   - **Meaning and bounds:** Measures the exact fraction of the red ROI tumor area that overlaps with or sits within `contact_margin_px` of a blood vessel. Because the numerator is a subset of `Tumor_ROI`, this ratio is strictly bounded to **`[0.0, 1.0]`** even when a tiny tumor is surrounded by thick vessels.
   - **Visual QA (Panel 3):** Draws green ROI vessels, red ROI tumor with a crisp tumor outline, and bright yellow pixels for the exact tumor area in contact with blood vessels.
   - **Special cases:** Returns `None` when no tumor channel is given (healthy control fish), or `None` with a clear warning if `Area(Tumor_ROI) == 0`.

---

## 5. Exact Local CLI Commands

Run commands from the repository root using your local virtual environment (`.\venv\Scripts\python.exe` on Windows or `venv/bin/python` on macOS/Linux).

### Run a Single 3-Channel Tumor-Bearing Fish

```powershell
.\venv\Scripts\python.exe -m src.modules.angiogenesis.composition_root `
  --stack shared/data/xephir/xephir_mdamb231_4dpi.tif `
  --output-dir outputs/xephir_e2e
```

### Run All 4 Local XePhIR Test Stacks in One Batch

```powershell
.\venv\Scripts\python.exe -m src.modules.angiogenesis.composition_root `
  --input-dir shared/data/xephir `
  --output-dir outputs/xephir_e2e
```

### Run Healthy-Control Mode (No Tumor Channel)

Pass `--no-tumor` (or `--tumor-channel -1`) to omit the tumor channel. The pipeline skips tumor segmentation, computes Metrics 1–3 cleanly, and sets `tumor_directed_sprout_count = None` and `tumor_vessel_contact_ratio = None`:

```powershell
.\venv\Scripts\python.exe -m src.modules.angiogenesis.composition_root `
  --stack shared/data/xephir/xephir_mdamb231_1dpi.tif `
  --no-tumor `
  --fish-id xephir_mdamb231_1dpi_healthy_ctrl `
  --output-dir outputs/xephir_e2e
```

### Run Tests Locally

```powershell
.\venv\Scripts\python.exe -m pytest -v
```
