# Model 1 inference: anatomical masks for the dissemination module

Model 1 is the body / yolk-sac segmentation network (MONAI 2-D U-Net, version **V2**). This page explains how to run it on a local computer, on a CPU (macOS included), and how its masks reach the dissemination module.

## What it produces

For each lateral brightfield image of one larva, at the image's original resolution (no resizing, no cropping, no post-processing):

| Output | Meaning |
|---|---|
| `label_map` (`<stem>_label.png`) | 0 = background, 1 = body excluding yolk sac, 2 = yolk sac |
| `whole_body_mask` (`<stem>_whole_body.png`) | larva **including** the yolk sac |
| `yolk_mask` (`<stem>_yolk.png`) | yolk sac |
| `body_excluding_yolk_mask` (`<stem>_body_excluding_yolk.png`) | larva **without** the yolk sac |
| quality-control warnings (`<stem>_qc.json`) | flags only; the masks are never changed |

The binary masks are exactly the regions of the label map, so whole body = body excluding yolk + yolk, with no overlap. In the PNG files a mask pixel is 255 and background is 0. Areas in `_qc.json` are in **pixels**.

## Setup (once)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-model1.txt
```

Copy the deployed model files from Drive into `models/body_yolk_segmentation/v2/`:

| File | Drive location | Required |
|---|---|---|
| `best.pt` | `runs/unet2d_model1_lateral_v1_v1.1-uncertain-pairs_s20261214_ft-v2/best.pt` | yes |
| `preferred_checkpoint.json` | same run directory | yes |
| `evaluation_summary.json` | `evaluations/final_test_unet2d_model1_lateral_v1_v1.1-uncertain-pairs_s20261214_ft-v2/` | recommended |

`*.pt` files are git-ignored: the weights never go into git. The two JSON files are small and may be committed as provenance.

## Running it

```bash
# whole pipeline (Model 1 -> dissemination module), masks written to data/test_results/anatomy/
python main.py --image path/to/larva_01.bmp path/to/larva_02.bmp

# Model 1 module on its own
python -m src.modules.body_yolk_segmentation --image larva_01.bmp --output-dir out/
```

| Option / variable | Default |
|---|---|
| `--model-dir` / `MODEL1_DIR` | `models/body_yolk_segmentation/v2` |
| `--device` / `MODEL1_DEVICE` | `cpu` (`cuda` on a machine with an NVIDIA GPU) |
| `--output-dir` | `data/test_results/anatomy` (main) or `data/test_results/body_yolk_segmentation` (module) |

Exit code 0 means every image was processed. Exit code 1 means at least one image was refused, with the reason logged. Exit code 2 means the model could not be loaded or verified.

From Python, through the shared port (this is how the dissemination module receives masks):

```python
from main import build_anatomy_provider
from src.modules.dissemination.application.use_cases.acquire_larva_anatomy import AcquireLarvaAnatomyUseCase

anatomy = AcquireLarvaAnatomyUseCase(build_anatomy_provider()).execute("larva_01.bmp")
anatomy.whole_body_mask, anatomy.yolk_mask, anatomy.body_excluding_yolk_mask, anatomy.label_map
anatomy.warnings, anatomy.provenance.checkpoint_sha256
```

## Model verification (automatic, every start)

Before any image is processed, `VerifiedCheckpointLoader` checks:

- **Checkpoint file:**
  - `best.pt` is read once, and its SHA-256 must equal `6ee00f33…fb27c8` (pinned in `config.py`);
  - the file is deserialised from the same bytes, with `weights_only=True`.
- **Checkpoint metadata:**
  - run id, epoch 7, model version v2 and the configuration fingerprint;
  - the stored configuration is consistent with that fingerprint;
  - selection metric `val_fg_dice`; no use of the test split recorded.
- **Preprocessing:** must equal the validated values. These are normalisation mean 193.6598 / std 53.7949 (train split only), padding to a multiple of 16, 1 input channel and 3 classes.
- **`preferred_checkpoint.json`:** must name V2 and lock the same SHA-256.
- **`evaluation_summary.json`:** if present, must have evaluated the same SHA-256 and must not come from a pipeline test. If it is missing, a warning is logged.
- **Network weights:** loaded strictly into the recorded architecture.

Any mismatch stops the program with `ModelArtifactError`. Nothing in the model directory is ever written. Preprocessing and inference are the unchanged validated adapter `MonaiBodyYolkSegmenter`: BT.601 grayscale, train-split normalisation, symmetric zero padding, fp32, arg-max, padding cropped.

## Accepted input (strict). Current deployment limitation

Model 1 was trained, selected and tested only on 8-bit lateral brightfield images of **190 × 1024 pixels** (height × width). Other inputs are refused with `InvalidImageError` and a reason. They are never resized, cropped or bit-depth converted, because that would be new, unvalidated preprocessing.

| Input | Result |
|---|---|
| 8-bit grayscale (`L`), 190 × 1024 | accepted |
| 24-bit RGB, 190 × 1024 (like the training BMPs) | accepted; converted with the BT.601 luma transform used in training (info flag if the channels differ) |
| 8-bit palette (`P`) without transparency, 190 × 1024 | accepted; expanded through the palette like the training data |
| any other size, including 1024 × 190 (rotated) | refused |
| 16-bit, 32-bit integer or float images | refused (no validated conversion to 8-bit) |
| alpha channel, 1-bit, CMYK / YCbCr / LAB, multi-page TIFF | refused |
| missing or unreadable file | refused |

Images from another microscope, magnification or crop must first be brought to this domain with a procedure that is itself validated. Model 1's performance on such images is unknown.

## Quality-control warnings

Warnings flag images to inspect. They do not alter masks, and their thresholds are deliberately wide heuristics: they were not calibrated on the training data or on the test split. See `MaskQualityThresholds`.

| Code | Severity | Meaning |
|---|---|---|
| `WHOLE_BODY_EMPTY` | critical | no larva segmented; the dissemination module refuses the image |
| `WHOLE_BODY_AREA_ATYPICAL` | warning | whole body outside 3–60 % of the image |
| `WHOLE_BODY_MULTIPLE_COMPONENTS` | warning | more than one region ≥ 50 px (several larvae or a broken mask) |
| `YOLK_EMPTY` | warning | no yolk sac segmented |
| `YOLK_MULTIPLE_COMPONENTS` | warning | yolk sac in more than one region ≥ 50 px |
| `YOLK_FRACTION_ATYPICAL` | warning | yolk sac outside 3–45 % of the whole body |
| `LOW_CONFIDENCE` | warning | more than 5 % of larva pixels have maximum class probability < 0.6 |
| `SMALL_FRAGMENTS` | info | fragments < 50 px (kept, since there is no post-processing) |
| `WHOLE_BODY_TOUCHES_BORDER` | info | the larva touches an image edge (may be cut off) |
| `RGB_INPUT_NOT_GRAY` | info | RGB input whose channels differ |

## CPU–GPU parity

All validated numbers come from a Colab GPU. Notebook `notebooks/model1/07_model1_cpu_gpu_parity.ipynb` runs a few **validation** images (never test images) on the GPU and on the Colab CPU, and exports `parity_fixture.npz` / `.json`. Put them into `models/body_yolk_segmentation/v2/parity/` (git-ignored), then run:

```bash
python -m pytest src/modules/body_yolk_segmentation/tests/test_cpu_gpu_parity.py -v -s
```

These tolerances were fixed in advance (`ParityTolerances`); do not loosen them:

| Measure, per image | Tolerance |
|---|---|
| max \|p_CPU − p_GPU\| | ≤ 0.01 |
| pixels with a different label | ≤ 0.05 % |
| Dice CPU vs GPU, per region | ≥ 0.999 |
| \|ΔDice vs annotation\| | ≤ 0.001 |

The test is skipped while the fixture is absent.

## Architecture

```
src/shared/contracts/            AnatomicalSegmentation, IAnatomicalSegmentationProvider, ModelProvenance,
                                 QualityWarning, AnatomicalLabel   (standard library only)
src/modules/body_yolk_segmentation   implements the port (ProduceAnatomicalSegmentationUseCase)
src/modules/dissemination            consumes the port (AcquireLarvaAnatomyUseCase)
main.py                              composition root: the only place that connects the two
```

The modules never import each other; `tests/test_architecture.py` enforces this together with the layer rules.

## Not in this phase

- Fluorescence detection and dissemination metrics.
- Vessel segmentation (Model 2) and angiogenesis.
- Physical units: areas are in pixels until a verified pixel size exists.
- Inputs other than 190 × 1024.
