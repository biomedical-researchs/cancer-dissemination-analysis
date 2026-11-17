"""
Presentation katmanı testleri (sahte Streamlit ile).

Bu testler Streamlit kurulu olmasa da çalışır. Gerçek Streamlit yerine
tests/presentation_support.py içindeki FakeStreamlit kullanılır; app ve
components modülleri test boyunca bu sahte modülle yüklenir, test bitince
her şey eski hâline döner.

Kullanıcı akışı, Streamlit'in çalışma şekli taklit edilerek test edilir:
her etkileşim (görsel yükleme, butona basma, kalibrasyonu değiştirme)
betiğin baştan çalışmasına yol açar, session_state ise korunur.

Gerçek Streamlit ile yapılan testler: tests/test_presentation_apptest.py
"""

import importlib
import runpy
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from src.domain.exceptions import (
    CellVisionBaseError,
    DimensionMismatchError,
    DomainRuleViolationError,
    InvalidImageError,
    NoCellDetectedError,
)
from tests.presentation_support import (
    CALLS,
    FakeStreamlit,
    FakeUpload,
    make_settings,
    make_use_case,
    png_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
PRESENTATION_MODULES = ("src.presentation.app", "src.presentation.components")


@pytest.fixture
def ui():
    """
    Sahte Streamlit'i kurar ve presentation modüllerini onunla yeniden yükler.
    Test bitince sys.modules ve paket öznitelikleri eski hâline getirilir; böylece
    gerçek Streamlit ile çalışan testler etkilenmez.
    """
    import src.presentation as package

    fake = FakeStreamlit()
    watched = ("streamlit",) + PRESENTATION_MODULES
    saved_modules = {name: sys.modules.get(name) for name in watched}
    saved_attrs = {attr: getattr(package, attr, None) for attr in ("app", "components")}

    sys.modules["streamlit"] = fake
    for name in PRESENTATION_MODULES:
        sys.modules.pop(name, None)
    app = importlib.import_module("src.presentation.app")
    components = importlib.import_module("src.presentation.components")
    CALLS["segment"] = 0

    yield types.SimpleNamespace(st=fake, app=app, components=components)

    for name, module in saved_modules.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
    for attr, value in saved_attrs.items():
        if value is None:
            if hasattr(package, attr):
                delattr(package, attr)
        else:
            setattr(package, attr, value)


def runner(ui, scenario="mixed"):
    """Betiği bir kez çalıştıran fonksiyon (Streamlit'in her rerun'ı gibi)."""
    settings = make_settings_for(ui)
    use_case = make_use_case(scenario)
    return lambda: ui.app.run(lambda: use_case, settings)


def make_settings_for(ui):
    return ui.app.AppSettings(**make_settings().__dict__)


# --------------------------------------------------------------------------
# Saf fonksiyonlar (components)
# --------------------------------------------------------------------------

class TestErrorMessages:
    @pytest.mark.parametrize(
        "error, expected",
        [
            (InvalidImageError("x"), "JPG or PNG image smaller than 15 MB"),
            (NoCellDetectedError("x"), "at least 70% confidence"),
            (DomainRuleViolationError("x"), "greater than zero"),
            (DimensionMismatchError("x"), "could not be aligned"),
            (CellVisionBaseError("x"), "could not be analyzed"),
            (RuntimeError("x"), "Something went wrong"),
        ],
    )
    def test_each_error_has_english_message(self, ui, error, expected):
        assert expected in ui.components.error_message(error, 15, 0.70)

    def test_turkish_details_are_not_shown_to_user(self, ui):
        message = ui.components.error_message(InvalidImageError("Dosya boş."), 15, 0.70)
        assert "Dosya" not in message


class TestFormatting:
    @pytest.mark.parametrize(
        "value, expected",
        [(None, "–"), (0.0, "–"), (12.345, "12.3 µm²"), (1234567.89, "1,234,567.9 µm²")],
    )
    def test_format_area(self, ui, value, expected):
        assert ui.components.format_area(value) == expected

    def test_accepted_types_strip_dot_and_sort(self, ui):
        assert ui.components.accepted_types({".png", ".jpg", ".jpeg"}) == ["jpeg", "jpg", "png"]


class TestResultsTable:
    def test_table_rows_and_columns(self, ui):
        output = make_use_case("mixed").execute("x.png", png_bytes(), 0.5)
        table = ui.components.build_results_table(output)

        assert isinstance(table, pd.DataFrame)
        assert list(table.columns) == ["ID", "Type", "Confidence", "Area (px)", "Area (µm²)", "Status"]
        cell, embryo = table.to_dict("records")
        assert cell == {
            "ID": "#1",
            "Type": "Cell",
            "Confidence": "92%",
            "Area (px)": 2500,
            "Area (µm²)": 625.0,
            "Status": "Measured",
        }
        assert embryo["Status"] == "Excluded (touches border)"
        assert pd.isna(embryo["Area (µm²)"])


# --------------------------------------------------------------------------
# Kullanıcı akışı (app.run)
# --------------------------------------------------------------------------

class TestUserFlow:
    def test_page_starts_with_header_and_upload_prompt(self, ui):
        ui.st.rerun(runner(ui))

        assert ui.st.names()[0] == "set_page_config"  # Streamlit'te ilk komut olmak zorunda
        assert ui.st.texts("title") == ["Cell Vision"]
        assert ui.st.texts("info") == ["Upload an image to start."]
        assert "button" not in ui.st.names()

    def test_uploader_accepts_only_allowed_types(self, ui):
        ui.st.rerun(runner(ui))
        _, _, kwargs = next(c for c in ui.st.calls if c[0] == "file_uploader")
        assert kwargs["type"] == ["jpeg", "jpg", "png"]

    def test_upload_shows_original_but_does_not_analyze(self, ui):
        ui.st.rerun(runner(ui), upload=FakeUpload("embryo.png", png_bytes()))

        assert ui.st.texts("button") == ["Analyze image"]
        assert len(ui.st.texts("image")) == 1  # Sadece orijinal
        assert CALLS["segment"] == 0
        assert "metric" not in ui.st.names()

    def test_analyze_shows_result_summary_table_and_downloads(self, ui):
        ui.st.rerun(runner(ui), upload=FakeUpload("embryo.png", png_bytes()), button_value=True, ratio=0.5)

        assert CALLS["segment"] == 1
        assert len(ui.st.texts("image")) == 2  # Orijinal + işaretlenmiş
        metrics = {args[0]: args[1] for n, args, _ in ui.st.calls if n == "metric"}
        assert metrics == {
            "Embryos measured": 0,
            "Cells measured": 1,
            "Excluded (border)": 1,
            "Avg. embryo area": "–",
            "Avg. cell area": "625.0 µm²",
        }
        assert "dataframe" in ui.st.names()
        downloads = [c for c in ui.st.calls if c[0] == "download_button"]
        assert [c[2]["mime"] for c in downloads] == ["image/png", "text/csv"]
        assert all(c[2]["data"] for c in downloads)  # Dosyalar gerçekten okunmuş

    def test_result_survives_rerun_without_running_model_again(self, ui):
        run = runner(ui)
        ui.st.rerun(run, upload=FakeUpload("embryo.png", png_bytes()), button_value=True)
        ui.st.rerun(run, button_value=False)  # Örn. indirme butonuna basıldı

        assert CALLS["segment"] == 1
        assert ui.st.names().count("metric") == 5

    def test_changing_calibration_asks_to_analyze_again(self, ui):
        run = runner(ui)
        ui.st.rerun(run, upload=FakeUpload("embryo.png", png_bytes()), button_value=True)
        ui.st.rerun(run, button_value=False, ratio=0.25)

        assert any("calibration has changed" in text for text in ui.st.texts("info"))
        assert "metric" not in ui.st.names()
        assert CALLS["segment"] == 1

    def test_changing_image_asks_to_analyze_again(self, ui):
        run = runner(ui)
        ui.st.rerun(run, upload=FakeUpload("embryo.png", png_bytes()), button_value=True)
        ui.st.rerun(run, upload=FakeUpload("other.png", png_bytes(310, 210)), button_value=False)

        assert any("has changed" in text for text in ui.st.texts("info"))
        assert "metric" not in ui.st.names()

    def test_removing_image_clears_result(self, ui):
        run = runner(ui)
        ui.st.rerun(run, upload=FakeUpload("embryo.png", png_bytes()), button_value=True)
        ui.st.rerun(run, upload=None, button_value=False)

        assert "analysis_result" not in ui.st.session_state
        assert ui.st.texts("info") == ["Upload an image to start."]

    def test_reanalyze_after_change_updates_result(self, ui):
        run = runner(ui)
        ui.st.rerun(run, upload=FakeUpload("embryo.png", png_bytes()), button_value=True, ratio=1.0)
        ui.st.rerun(run, button_value=True, ratio=2.0)

        assert CALLS["segment"] == 2
        metrics = {args[0]: args[1] for n, args, _ in ui.st.calls if n == "metric"}
        assert metrics["Avg. cell area"] == "10,000.0 µm²"  # 2500 px * 2²


class TestErrorsInFlow:
    def test_no_object_above_threshold(self, ui):
        ui.st.rerun(runner(ui, "weak"), upload=FakeUpload("x.png", png_bytes()), button_value=True)

        assert ui.st.texts("error") == [
            "No embryo or cell was detected with at least 70% confidence. Try a sharper, well-lit image."
        ]
        assert "metric" not in ui.st.names()

    def test_corrupted_file(self, ui):
        ui.st.rerun(runner(ui), upload=FakeUpload("broken.png", b"not an image"), button_value=True)

        assert ui.st.texts("warning") == ["This file cannot be previewed. It may not be a valid image."]
        assert "JPG or PNG" in ui.st.texts("error")[0]
        assert CALLS["segment"] == 0

    def test_corrupted_file_preview_does_not_stop_page(self, ui):
        ui.st.rerun(runner(ui), upload=FakeUpload("broken.png", b"not an image"), button_value=False)

        assert "This file cannot be previewed" in ui.st.texts("warning")[0]
        assert ui.st.texts("button") == ["Analyze image"]  # Sayfa çökmedi, akış devam ediyor

    def test_error_clears_previous_result(self, ui):
        run_ok = runner(ui)
        ui.st.rerun(run_ok, upload=FakeUpload("x.png", png_bytes()), button_value=True)
        ui.st.rerun(runner(ui, "weak"), button_value=True)

        assert "analysis_result" not in ui.st.session_state
        assert "metric" not in ui.st.names()

    def test_all_objects_on_border_warns_but_shows_result(self, ui):
        ui.st.rerun(runner(ui, "all_edge"), upload=FakeUpload("x.png", png_bytes()), button_value=True)

        assert ui.st.texts("warning") == [
            "All detected objects touch the image border, so none of them could be measured."
        ]
        assert ui.st.names().count("metric") == 5

    def test_unexpected_error_is_shown_politely(self, ui):
        class Broken:
            def execute(self, *args):
                raise RuntimeError("boom")

        ui.st.rerun(
            lambda: ui.app.run(lambda: Broken(), make_settings_for(ui)),
            upload=FakeUpload("x.png", png_bytes()),
            button_value=True,
        )
        assert ui.st.texts("error") == ["Something went wrong while analyzing the image. Please try again."]

    def test_missing_model_stops_page_with_instructions(self, ui):
        def missing():
            raise FileNotFoundError("weights")

        ui.st.rerun(lambda: ui.app.run(missing, make_settings_for(ui)))

        assert "best_model.pt" in ui.st.texts("error")[0]
        assert "file_uploader" not in ui.st.names()

    def test_model_load_failure_stops_page(self, ui):
        def broken():
            raise RuntimeError("CUDA error")

        ui.st.rerun(lambda: ui.app.run(broken, make_settings_for(ui)))

        assert ui.st.texts("error") == ["The model could not be loaded. Please check the terminal for details."]
        assert "file_uploader" not in ui.st.names()


# --------------------------------------------------------------------------
# main.py (composition root)
# --------------------------------------------------------------------------

class TestMain:
    @pytest.fixture
    def main_globals(self, ui, monkeypatch, tmp_path):
        """main.py'yi sahte Streamlit ve sahte ultralytics ile çalıştırır."""
        import config

        monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=object))
        monkeypatch.setattr(config, "WEIGHTS_PATH", tmp_path / "missing.pt")
        return runpy.run_path(str(ROOT / "main.py"), run_name="__main__")

    def test_missing_weights_message_on_start(self, ui, main_globals):
        assert "best_model.pt" in ui.st.texts("error")[0]

    def test_resolve_device_keeps_explicit_value(self, main_globals):
        assert main_globals["resolve_device"]("cpu") == "cpu"
        assert main_globals["resolve_device"]("mps") == "mps"

    def test_resolve_device_auto_picks_a_known_device(self, main_globals):
        assert main_globals["resolve_device"]("auto") in {"mps", "0", "cpu"}

    def test_resolve_device_auto_without_torch_is_cpu(self, main_globals, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
        assert main_globals["resolve_device"]("auto") == "cpu"


def test_config_values_match_documentation():
    import config

    assert config.CONFIDENCE_THRESHOLD == 0.70
    assert config.MAX_FILE_SIZE_BYTES == 15 * 1024 * 1024
    assert config.ALLOWED_EXTENSIONS == {".jpg", ".jpeg", ".png"}
    assert config.DEFAULT_PIXEL_TO_UM_RATIO > 0
    assert config.WEIGHTS_PATH.name == "best_model.pt"


def test_streamlit_upload_limit_matches_config():
    import config

    toml_text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert f"maxUploadSize = {config.MAX_FILE_SIZE_MB}" in toml_text
