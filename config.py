"""
Tüm dosya yolları ve sabit ayarlar tek merkezden burada yönetilir.
Bir yolu veya ayarı değiştirmek için sadece bu dosyaya dokunulur.
Yollar pathlib ile kurulduğu için Mac ve Windows'ta aynı şekilde çalışır.
"""

from pathlib import Path

# --- Yollar ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "sample_images"
RESULTS_DIR = DATA_DIR / "test_results"
WEIGHTS_PATH = BASE_DIR / "weights" / "best_model.pt"

# --- Dosya kuralları (Application) ----------------------------------------
ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
MAX_FILE_SIZE_MB = 15  # .streamlit/config.toml içindeki maxUploadSize ile aynı tutulmalı
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# --- Domain kuralları -----------------------------------------------------
CONFIDENCE_THRESHOLD = 0.70  # Kural 1: Bu değerin altındaki nesneler elenir

# Piksel–mikrometre oranı (1 piksel kaç µm). Yer tutucu değerdir:
# gerçek mikroskop kalibrasyonu bulununca burası güncellenmelidir.
# Kullanıcı arayüzden de değiştirebilir.
DEFAULT_PIXEL_TO_UM_RATIO = 1.0

# --- Model ----------------------------------------------------------------
MODEL_MIN_CONFIDENCE = 0.25  # Modelin döndüreceği en düşük skor (eşik altı tespitler loglanır)
MODEL_IMAGE_SIZE = 640  # Eğitimdeki imgsz ile aynı olmalı

# "auto": Apple Silicon'da "mps", NVIDIA ekran kartında "0" (CUDA), diğer durumlarda "cpu".
# Elle seçmek için "mps", "cpu" veya "0" yazılabilir.
DEVICE = "auto"

# --- Logging --------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - [%(levelname)s] - %(name)s: %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
