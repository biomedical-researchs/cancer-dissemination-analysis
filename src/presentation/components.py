"""
Arayüzün tekrar kullanılabilir parçaları.

İki tür fonksiyon vardır:
  - Saf fonksiyonlar (error_message, build_results_table, format_area):
    Streamlit çağırmaz, test edilebilir.
  - render_* fonksiyonları: ekrana bir şey çizer.

Arayüz metinleri İngilizcedir (hedef kullanıcı Prof. Sittaramane).
"""

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import streamlit as st

from src.application.dtos import AnalysisOutputDTO
from src.domain.exceptions import (
    CellVisionBaseError,
    DimensionMismatchError,
    DomainRuleViolationError,
    InvalidImageError,
    NoCellDetectedError,
)

# Görsel üzerindeki renklerle aynı (cv2_service.VALID_COLOR / EDGE_COLOR)
GREEN_HEX = "#00C800"
RED_HEX = "#E61E1E"


# --------------------------------------------------------------------------
# Saf fonksiyonlar
# --------------------------------------------------------------------------

def error_message(error: Exception, max_file_size_mb: int, threshold: float) -> str:
    """
    Hata türünü kullanıcının anlayacağı İngilizce bir mesaja çevirir.
    Teknik ayrıntı (Türkçe hata metni) gösterilmez, loglarda kalır.
    """
    if isinstance(error, InvalidImageError):
        return (
            "This file could not be used. Please upload a JPG or PNG image "
            f"smaller than {max_file_size_mb} MB."
        )
    if isinstance(error, NoCellDetectedError):
        return (
            f"No embryo or cell was detected with at least {threshold:.0%} confidence. "
            "Try a sharper, well-lit image."
        )
    if isinstance(error, DomainRuleViolationError):
        return "The calibration value must be greater than zero."
    if isinstance(error, DimensionMismatchError):
        return "The detected regions could not be aligned with the image. Please try another image."
    if isinstance(error, CellVisionBaseError):
        return "The image could not be analyzed. Please try another image."
    return "Something went wrong while analyzing the image. Please try again."


def format_area(value: Optional[float]) -> str:
    """Alan değerini binlik ayraçla gösterir; değer yoksa uzun tire yerine '–' kullanır."""
    if value is None or value == 0:
        return "–"
    return f"{value:,.1f} µm²"


def build_results_table(output: AnalysisOutputDTO) -> pd.DataFrame:
    """Nesne bazlı sonuçları arayüzde gösterilecek tabloya çevirir."""
    rows = [
        {
            "ID": f"#{obj.id}",
            "Type": obj.object_class.capitalize(),
            "Confidence": f"{obj.confidence:.0%}",
            "Area (px)": int(obj.pixel_area),
            "Area (µm²)": round(obj.area_um2, 1) if obj.area_um2 is not None else None,
            "Status": "Excluded (touches border)" if obj.is_edge else "Measured",
        }
        for obj in output.objects
    ]
    columns = ["ID", "Type", "Confidence", "Area (px)", "Area (µm²)", "Status"]
    return pd.DataFrame(rows, columns=columns)


def accepted_types(extensions: Iterable[str]) -> list:
    """config uzantılarını Streamlit'in beklediği biçime çevirir: '.png' -> 'png'."""
    return sorted(ext.lstrip(".") for ext in extensions)


# --------------------------------------------------------------------------
# Ekrana çizen fonksiyonlar
# --------------------------------------------------------------------------

def render_header() -> None:
    st.title("Cell Vision")
    st.caption(
        "Automatic detection and area measurement of zebrafish embryos and cells "
        "in microscope images."
    )


def render_sidebar(default_ratio: float, threshold: float) -> float:
    """Kalibrasyon girişini ve açıklamaları gösterir; girilen oranı döner."""
    with st.sidebar:
        st.header("Settings")
        ratio = st.number_input(
            "Calibration (µm per pixel)",
            min_value=0.0001,
            value=float(default_ratio),
            step=0.01,
            format="%.4f",
            help=(
                "How many micrometers one pixel represents. "
                "Use the value from your microscope's calibration."
            ),
        )
        if ratio == 1.0:
            st.caption("Default value. Enter your microscope's calibration for real µm² results.")

        st.divider()
        st.subheader("How to read the result")
        st.markdown(
            f"<span style='color:{GREEN_HEX}'>■</span> **Measured**: fully visible object<br>"
            f"<span style='color:{RED_HEX}'>■</span> **Excluded**: touches the image border, "
            "so it is not fully visible and is not measured",
            unsafe_allow_html=True,
        )
        st.caption(f"Only detections with at least {threshold:.0%} confidence are shown.")
    return ratio


def render_summary(output: AnalysisOutputDTO) -> None:
    """Özet sayıları kartlar hâlinde gösterir."""
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Embryos measured", output.counts.get("embryo", 0))
    col2.metric("Cells measured", output.counts.get("cell", 0))
    col3.metric("Excluded (border)", output.edge_count)
    col4.metric("Avg. embryo area", format_area(output.average_area_um2.get("embryo")))
    col5.metric("Avg. cell area", format_area(output.average_area_um2.get("cell")))

    if output.edge_count and not any(output.counts.values()):
        st.warning("All detected objects touch the image border, so none of them could be measured.")


def render_results_table(output: AnalysisOutputDTO) -> None:
    st.subheader("Detected objects")
    st.dataframe(build_results_table(output), hide_index=True)


def render_downloads(output: AnalysisOutputDTO) -> None:
    """Kaydedilen görsel ve CSV için indirme butonları."""
    col1, col2 = st.columns(2)
    image_path = Path(output.saved_image_path)
    metrics_path = Path(output.saved_metrics_path)

    if image_path.is_file():
        col1.download_button(
            "Download annotated image (PNG)",
            data=image_path.read_bytes(),
            file_name=image_path.name,
            mime="image/png",
        )
    if metrics_path.is_file():
        col2.download_button(
            "Download measurements (CSV)",
            data=metrics_path.read_bytes(),
            file_name=metrics_path.name,
            mime="text/csv",
        )
    st.caption(
        f"Ratio used: {output.pixel_to_um_ratio:g} µm/px · "
        f"Analysis time: {output.inference_time_ms / 1000:.1f} s · "
        f"Saved to: {image_path.parent.name}/"
    )
