# cancer-dissemination-analysis

Quantitative analysis of zebrafish cancer xenografts from lateral microscopy
images: **dissemination** (how far cancer cells spread from the injection site)
and **angiogenesis** (new vessels around the tumor), measured on the same fish.

```text
src/
├── shared/            # one image loader, Model 1 (body + yolk), shared models/interfaces
├── modules/
│   ├── angiogenesis/  # 4 vessel metrics          (docs/ANGIOGENESIS_ARCHITECTURE.md)
│   └── dissemination/ # 4 dissemination metrics   (docs/DISSEMINATION_ARCHITECTURE.md)
├── application/       # AnalyzeSpecimenUseCase: load once, Model 1 once, run both modules
├── infrastructure/    # specimen_summary.csv writer
└── presentation/web/  # local web UI              (docs/WEB_UI.md)
main.py                # unified CLI
```

The two modules never import each other; they share only `src/shared/`.

## Setup

```bash
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/pip install --no-deps ./vendor/vessel_metrics
venv/bin/pip install torch monai          # Model 1 inference
```

Sample data: `shared/data/xephir/*.tif` (channels `[Brightfield, Vasculature, Tumor]`).
Model 1 weights: `shared/models/model1_best.pt`.

## Unified pipeline (`main.py`)

Each fish is read once and Model 1 runs once; then angiogenesis and/or
dissemination run on the same masks.

```bash
# All four XePhIR stacks, both modules, plus specimen_summary.csv
venv/bin/python main.py --input-dir shared/data/xephir --output-dir outputs/run1

# One module only
venv/bin/python main.py --stack shared/data/xephir/xephir_mdamb231_4dpi.tif --mode dissemination --output-dir outputs/run1
venv/bin/python main.py --stack shared/data/xephir/xephir_mdamb231_4dpi.tif --mode angiogenesis --output-dir outputs/run1

# Healthy control (no tumor channel): angiogenesis only, automatically
venv/bin/python main.py --stack shared/data/xephir/xephir_mdamb231_1dpi.tif --no-tumor \
    --fish-id xephir_mdamb231_1dpi_healthy_ctrl --output-dir outputs/run1

# No vessel channel: dissemination only, automatically
venv/bin/python main.py --stack shared/data/xephir/xephir_mdamb231_2dpi.tif --no-vessels --output-dir outputs/run1

# Separate 2D files and a calibration applied to both modules
venv/bin/python main.py --brightfield-path bf.png --vasculature-path green.png --tumor-path red.png \
    --pixel-size-um 2.2727 --output-dir outputs/run1
```

| `--mode` | Runs |
| :--- | :--- |
| `both` (default) | angiogenesis if a vessel channel exists, dissemination if a tumor channel exists |
| `angiogenesis` | angiogenesis (needs a vessel channel) |
| `dissemination` | dissemination (needs a tumor channel) |

Errors in one fish (missing file, wrong channel, a mode without its channel)
are reported as `[ERROR]` and that fish is skipped; the batch continues. Exit
code: `0` all fish analyzed, `1` some fish skipped, `2` invalid arguments. The
module CLIs behave the same way.

Outputs in `--output-dir`: `angiogenesis_metrics.csv`, `<fish>_qa_overlay.png`,
`dissemination_metrics.csv`, `<fish>_dissemination_qa.png`, `specimen_summary.csv`.

Module parameters: `--yolk-expansion-ratio`, `--contact-margin-px`,
`--tumor-angle-deg`, `--max-tumor-sprout-distance-px`, `--border-exclusion-px`
(angiogenesis); `--primary-zone-expansion-ratio`, `--min-focus-px`,
`--cell-threshold`, `--no-crosstalk-correction` (dissemination).

## Each module on its own

```bash
venv/bin/python -m src.modules.dissemination --input-dir shared/data/xephir --output-dir outputs/dissemination
venv/bin/python -m src.modules.dissemination --stack shared/data/xephir/xephir_mdamb231_2dpi.tif --pixel-size-um 2.2727
venv/bin/python -m src.modules.angiogenesis  --input-dir shared/data/xephir --output-dir outputs/angiogenesis
venv/bin/python -m src.modules.angiogenesis  --stack shared/data/xephir/xephir_mdamb231_1dpi.tif --no-tumor
```

## Web UI

```bash
venv/bin/python -m src.presentation.web      # http://127.0.0.1:8770
```

Paired fish analysis, dissemination and angiogenesis screens, all numbers from
the Python pipeline. See `docs/WEB_UI.md`.

## Tests

```bash
venv/bin/python -m pytest -v                                 # all tests
venv/bin/python -m pytest tests/test_web_matches_cli.py -v   # real pipeline: web == CLI (needs torch + Model 1)
```
