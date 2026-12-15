"""Centralized project paths, logging and deployed-model configuration."""

import os
from pathlib import Path

# --- Paths ----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = DATA_DIR / "test_results"
MODELS_DIR = BASE_DIR / "models"

# --- Logging --------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - [%(levelname)s] - %(name)s: %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"

# --- Model 1: body / yolk-sac segmentation (deployed V2) -------------------
# The weights are not in git (see .gitignore). Copy best.pt, preferred_checkpoint.json
# and evaluation_summary.json from Drive into MODEL1_DIR. Only the location and the
# device may be overridden; the pinned identity below may not.
MODEL1_DIR = Path(os.environ.get("MODEL1_DIR", str(MODELS_DIR / "body_yolk_segmentation" / "v2")))
MODEL1_DEVICE = os.environ.get("MODEL1_DEVICE", "cpu")          # "cpu" (macOS, default) or "cuda"

MODEL1_CHECKPOINT_SHA256 = "6ee00f337b5732053162206e860027526a8ff9cffd5b8520885a85bc58fb27c8"
MODEL1_RUN_ID = "unet2d_model1_lateral_v1_v1.1-uncertain-pairs_s20261214_ft-v2"
MODEL1_VERSION = "v2"
MODEL1_PREFERRED_MODEL = "V2"
MODEL1_EPOCH = 7
MODEL1_CONFIG_FINGERPRINT = "ea91b61740d349114654f1a268742a1bf357b51769675e06f54f039b49374e7d"
MODEL1_NORM_MEAN = 193.6598          # train-split statistics (validated preprocessing)
MODEL1_NORM_STD = 53.7949
MODEL1_PAD_DIVISOR = 16

# Validated input domain (strict): 8-bit lateral brightfield images, H x W = 190 x 1024
MODEL1_INPUT_HEIGHT = 190
MODEL1_INPUT_WIDTH = 1024

# --- Dissemination analysis -------------------------------------------------
# Verified pixel size in micrometres per pixel; None = report pixels only.
DISSEMINATION_PIXEL_SIZE_UM = None
