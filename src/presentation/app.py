"""
Streamlit arayüzünün sayfa düzeni ve kullanıcı akışı.

Bu modül Infrastructure katmanını bilmez. Use Case'i hazır hâlde, main.py'nin
verdiği get_use_case fonksiyonundan alır.

Akış:
  1. Kullanıcı kalibrasyonu (kenar çubuğu) ve görseli seçer.
  2. "Analyze image" butonuna basar.
  3. Sonuç session_state'e yazılır. İndirme butonları sayfayı yeniden
     çalıştırsa bile sonuç kaybolmaz; aynı görsel ve ayar için model tekrar çalışmaz.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, FrozenSet

import streamlit as st

from src.application.use_cases import AnalyzeMicroscopeImageUseCase
from src.domain.exceptions import CellVisionBaseError
from src.presentation import components

logger = logging.getLogger(__name__)

RESULT_KEY = "analysis_result"
RESULT_ID_KEY = "analysis_result_id"


@dataclass(frozen=True)
class AppSettings:
    """main.py'nin config.py'den okuyup arayüze verdiği ayarlar."""

    default_pixel_to_um_ratio: float
    confidence_threshold: float
    max_file_size_mb: int
    allowed_extensions: FrozenSet[str]
    weights_path: Path


def run(get_use_case: Callable[[], AnalyzeMicroscopeImageUseCase], settings: AppSettings) -> None:
    st.set_page_config(page_title="Cell Vision", page_icon="🔬", layout="wide")
    components.render_header()

    ratio = components.render_sidebar(settings.default_pixel_to_um_ratio, settings.confidence_threshold)

    use_case = _load_use_case(get_use_case, settings)
    if use_case is None:
        return

    uploaded = st.file_uploader(
        "Upload a microscope image",
        type=components.accepted_types(settings.allowed_extensions),
        help=f"JPG or PNG, up to {settings.max_file_size_mb} MB.",
    )
    if uploaded is None:
        st.info("Upload an image to start.")
        _clear_result()
        return

    file_bytes = uploaded.getvalue()
    analysis_id = (uploaded.name, len(file_bytes), ratio)

    original_col, result_col = st.columns(2)
    with original_col:
        st.subheader("Original")
        try:
            st.image(file_bytes)
        except Exception:
            # Uzantısı doğru ama içeriği görüntü olmayan dosyalar önizlemede çöker.
            # Sayfa durmaz; analiz butonu kullanıcıya düzgün bir hata mesajı gösterir.
            logger.warning("Önizleme gösterilemedi: %s", uploaded.name)
            st.warning("This file cannot be previewed. It may not be a valid image.")

    if st.button("Analyze image", type="primary"):
        _analyze(use_case, uploaded.name, file_bytes, ratio, analysis_id, settings)

    output = st.session_state.get(RESULT_KEY)
    has_current_result = output is not None and st.session_state.get(RESULT_ID_KEY) == analysis_id

    with result_col:
        st.subheader("Result")
        if has_current_result:
            st.image(output.annotated_image)
        elif output is not None:
            st.info("The image or calibration has changed. Click **Analyze image** to update the result.")
        else:
            st.caption("The annotated image will appear here.")

    if has_current_result:
        st.divider()
        components.render_summary(output)
        components.render_results_table(output)
        components.render_downloads(output)


def _load_use_case(get_use_case, settings: AppSettings):
    """Model yüklenemezse kullanıcıya ne yapacağını söyler ve None döner."""
    try:
        return get_use_case()
    except FileNotFoundError:
        logger.error("Model ağırlık dosyası bulunamadı: %s", settings.weights_path)
        st.error(
            "The trained model file was not found. Place **best_model.pt** in the "
            f"**{settings.weights_path.parent.name}/** folder and refresh the page."
        )
    except Exception:
        logger.exception("Model yüklenirken beklenmeyen hata.")
        st.error("The model could not be loaded. Please check the terminal for details.")
    return None


def _analyze(use_case, file_name, file_bytes, ratio, analysis_id, settings: AppSettings) -> None:
    with st.spinner("Analyzing the image..."):
        try:
            output = use_case.execute(file_name, file_bytes, ratio)
        except CellVisionBaseError as error:
            logger.warning("Analiz tamamlanamadı (%s): %s", type(error).__name__, error)
            _clear_result()
            st.error(components.error_message(error, settings.max_file_size_mb, settings.confidence_threshold))
            return
        except Exception as error:
            logger.exception("Analiz sırasında beklenmeyen hata.")
            _clear_result()
            st.error(components.error_message(error, settings.max_file_size_mb, settings.confidence_threshold))
            return

    st.session_state[RESULT_KEY] = output
    st.session_state[RESULT_ID_KEY] = analysis_id


def _clear_result() -> None:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(RESULT_ID_KEY, None)
