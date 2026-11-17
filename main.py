"""
Uygulamanın giriş noktası ve composition root'u.

Çalıştırmak için proje kök dizininde:
    streamlit run main.py

Görevleri:
  1. Logging'i bir kez yapılandırmak.
  2. Infrastructure implementasyonlarını oluşturup Use Case'e enjekte etmek
     (Dependency Injection). Katmanların birbirine bağlandığı tek yer burasıdır.
  3. Presentation katmanını başlatmak.

Streamlit her kullanıcı etkileşiminde bu dosyayı baştan çalıştırır. Modelin her
seferinde yeniden yüklenmemesi için Use Case @st.cache_resource ile bir kez kurulur.
"""

import logging

import streamlit as st

import config
from src.application.use_cases import AnalyzeMicroscopeImageUseCase
from src.presentation.app import AppSettings, run

# basicConfig kök logger'da handler varsa hiçbir şey yapmaz; Streamlit'in her
# yeniden çalıştırmasında tekrar çağrılması güvenlidir (tek yapılandırma).
logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger("cell_vision")


def resolve_device(device: str):
    """config.DEVICE "auto" ise makineye uygun cihazı seçer."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "0"
    except ImportError:
        pass
    return "cpu"


@st.cache_resource(show_spinner="Loading the model...")
def build_use_case() -> AnalyzeMicroscopeImageUseCase:
    """Tüm servisleri oluşturur ve Use Case'e enjekte eder. Uygulama başına bir kez çalışır."""
    # Infrastructure importları burada: ultralytics/torch yüklemesi ağırdır ve
    # sadece Use Case gerçekten kurulurken gerekir.
    from src.infrastructure.cv2_service import (
        FileResultStorage,
        OpenCVImageLoader,
        OpenCVMeasurementService,
        OpenCVVisualizationService,
    )
    from src.infrastructure.yolo_service import YoloSegmentationService

    device = resolve_device(config.DEVICE)
    logger.info("Use Case kuruluyor (cihaz: %s).", device)

    return AnalyzeMicroscopeImageUseCase(
        image_loader=OpenCVImageLoader(),
        segmentation_service=YoloSegmentationService(
            weights_path=config.WEIGHTS_PATH,
            min_confidence=config.MODEL_MIN_CONFIDENCE,
            image_size=config.MODEL_IMAGE_SIZE,
            device=device,
        ),
        measurement_service=OpenCVMeasurementService(),
        visualization_service=OpenCVVisualizationService(),
        result_storage=FileResultStorage(config.RESULTS_DIR),
        allowed_extensions=config.ALLOWED_EXTENSIONS,
        max_file_size_bytes=config.MAX_FILE_SIZE_BYTES,
        confidence_threshold=config.CONFIDENCE_THRESHOLD,
    )


run(
    get_use_case=build_use_case,
    settings=AppSettings(
        default_pixel_to_um_ratio=config.DEFAULT_PIXEL_TO_UM_RATIO,
        confidence_threshold=config.CONFIDENCE_THRESHOLD,
        max_file_size_mb=config.MAX_FILE_SIZE_MB,
        allowed_extensions=config.ALLOWED_EXTENSIONS,
        weights_path=config.WEIGHTS_PATH,
    ),
)
