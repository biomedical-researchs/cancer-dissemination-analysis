"""Central project paths and logging settings."""

from pathlib import Path

# --- Paths ----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = DATA_DIR / "test_results"

# The single local Model 1 checkpoint (body and yolk segmentation).
DEFAULT_MODEL1_PATH = BASE_DIR / "shared" / "models" / "model1_best.pt"

# --- Logging --------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - [%(levelname)s] - %(name)s: %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
