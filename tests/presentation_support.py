"""
Presentation testleri için ortak yardımcılar (test dosyası değildir).

İçerik:
  - FakeStreamlit : Streamlit kurulu olmadan arayüz akışını test etmek için
                    Streamlit'in kullandığımız fonksiyonlarını taklit eden modül.
  - FakeUpload    : st.file_uploader'ın döndürdüğü nesnenin taklidi.
  - make_use_case : Gerçek OpenCV servisleri + sahte segmenter ile Use Case kurar.
  - SETTINGS      : Testlerde kullanılan AppSettings.
"""

import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

from src.application.dtos import Detection
from src.application.interfaces import ISegmentationService
from src.application.use_cases import AnalyzeMicroscopeImageUseCase
from src.infrastructure.cv2_service import (
    FileResultStorage,
    OpenCVImageLoader,
    OpenCVMeasurementService,
    OpenCVVisualizationService,
)

WIDTH, HEIGHT = 300, 200
ALLOWED = frozenset({".jpg", ".jpeg", ".png"})

# Segmenter'ın kaç kez çağrıldığı. Streamlit her etkileşimde betiği baştan
# çalıştırdığı için sayaç modül düzeyinde tutulur.
CALLS = {"segment": 0}


def png_bytes(width=WIDTH, height=HEIGHT) -> bytes:
    image = np.full((height, width, 3), 90, dtype=np.uint8)
    return cv2.imencode(".png", image)[1].tobytes()


def _square(x_min, y_min, x_max, y_max):
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[y_min : y_max + 1, x_min : x_max + 1] = True
    return mask


# Segmenter senaryoları
SCENARIOS = {
    # Ortada ölçülen bir hücre + sol üstte kenara değen bir embriyo
    "mixed": lambda: [
        Detection(1, 0.92, (50, 50, 99, 99), _square(50, 50, 99, 99)),
        Detection(0, 0.81, (0, 0, 19, 19), _square(0, 0, 19, 19)),
    ],
    # Eşiği geçen nesne yok
    "weak": lambda: [Detection(1, 0.30, (50, 50, 99, 99), _square(50, 50, 99, 99))],
    # Bütün nesneler kenarda
    "all_edge": lambda: [Detection(1, 0.90, (0, 0, 19, 19), _square(0, 0, 19, 19))],
}


class ScenarioSegmenter(ISegmentationService):
    def __init__(self, scenario: str):
        self._scenario = scenario

    def segment(self, image):
        CALLS["segment"] += 1
        return SCENARIOS[self._scenario]()


_RESULTS_DIR = Path(tempfile.mkdtemp(prefix="cell_vision_ui_test_"))


def make_use_case(scenario: str = "mixed") -> AnalyzeMicroscopeImageUseCase:
    return AnalyzeMicroscopeImageUseCase(
        image_loader=OpenCVImageLoader(),
        segmentation_service=ScenarioSegmenter(scenario),
        measurement_service=OpenCVMeasurementService(),
        visualization_service=OpenCVVisualizationService(),
        result_storage=FileResultStorage(_RESULTS_DIR),
        allowed_extensions=ALLOWED,
        max_file_size_bytes=15 * 1024 * 1024,
        confidence_threshold=0.70,
    )


def make_settings():
    # AppSettings, app modülü test sırasında farklı Streamlit ile yüklenebildiği için
    # çağrı anında içe aktarılır.
    from src.presentation.app import AppSettings

    return AppSettings(
        default_pixel_to_um_ratio=1.0,
        confidence_threshold=0.70,
        max_file_size_mb=15,
        allowed_extensions=ALLOWED,
        weights_path=Path("weights/best_model.pt"),
    )


class FakeUpload:
    """streamlit.runtime.uploaded_file_manager.UploadedFile'ın kullandığımız kısmı."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


# --------------------------------------------------------------------------
# Sahte Streamlit
# --------------------------------------------------------------------------

class _Container:
    """st.sidebar, st.columns(...) ve st.spinner(...) gibi 'with' ile kullanılan kaplar."""

    def __init__(self, st, name):
        self._st = st
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, attr):
        return getattr(self._st, attr)


class FakeStreamlit(types.ModuleType):
    """
    Çağrılan her Streamlit fonksiyonunu self.calls listesine (ad, argümanlar) olarak kaydeder.
    Kullanıcı etkileşimi şu alanlarla simüle edilir:
        upload        : file_uploader'ın döndüreceği FakeUpload veya None
        button_value  : "Analyze image" butonuna basıldı mı
        ratio         : number_input'un döndüreceği kalibrasyon değeri
    session_state gerçek Streamlit'teki gibi yeniden çalıştırmalar arasında korunur.
    """

    def __init__(self):
        super().__init__("streamlit")
        self.calls = []
        self.session_state = {}
        self.upload = None
        self.button_value = False
        self.ratio = 1.0
        self.sidebar = _Container(self, "sidebar")

    # --- Kayıt yardımcıları -------------------------------------------------
    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    def names(self):
        return [name for name, _, _ in self.calls]

    def texts(self, name):
        """Belirli bir türdeki çağrıların ilk argümanları (mesaj metinleri)."""
        return [args[0] for n, args, _ in self.calls if n == name and args]

    def rerun(self, run_fn, **interaction):
        """Kullanıcı etkileşimini uygular ve betiği baştan çalıştırır (Streamlit gibi)."""
        for key, value in interaction.items():
            setattr(self, key, value)
        self.calls.clear()
        run_fn()

    # --- Taklit edilen Streamlit API'si ------------------------------------
    def set_page_config(self, **kwargs):
        self._record("set_page_config", **kwargs)

    def title(self, text, **kwargs):
        self._record("title", text)

    def header(self, text, **kwargs):
        self._record("header", text)

    def subheader(self, text, **kwargs):
        self._record("subheader", text)

    def caption(self, text, **kwargs):
        self._record("caption", text)

    def markdown(self, text, **kwargs):
        self._record("markdown", text, **kwargs)

    def divider(self):
        self._record("divider")

    def info(self, text, **kwargs):
        self._record("info", text)

    def warning(self, text, **kwargs):
        self._record("warning", text)

    def error(self, text, **kwargs):
        self._record("error", text)

    def image(self, image, **kwargs):
        # Gerçek st.image gibi: bayt olarak verilen görüntü okunamıyorsa hata fırlatır.
        if isinstance(image, (bytes, bytearray)):
            decoded = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is None:
                raise ValueError("cannot identify image file")
        self._record("image", image)

    def number_input(self, label, **kwargs):
        self._record("number_input", label, **kwargs)
        return self.ratio

    def file_uploader(self, label, **kwargs):
        self._record("file_uploader", label, **kwargs)
        return self.upload

    def button(self, label, **kwargs):
        self._record("button", label, **kwargs)
        return self.button_value

    def spinner(self, text="", **kwargs):
        self._record("spinner", text)
        return _Container(self, "spinner")

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_Container(self, f"column{i}") for i in range(count)]

    def metric(self, label, value, **kwargs):
        self._record("metric", label, value)

    def dataframe(self, data, **kwargs):
        self._record("dataframe", data, **kwargs)

    def download_button(self, label, data=None, file_name=None, mime=None, **kwargs):
        self._record("download_button", label, file_name=file_name, mime=mime, data=data)

    def cache_resource(self, func=None, **kwargs):
        def decorator(fn):
            cache = {}

            def wrapper():
                if "value" not in cache:
                    cache["value"] = fn()
                return cache["value"]

            return wrapper

        return decorator(func) if func is not None else decorator
