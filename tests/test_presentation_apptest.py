"""
Presentation katmanı testleri (gerçek Streamlit ile).

Streamlit'in resmi test aracı AppTest kullanılır: arayüz tarayıcı açılmadan
gerçek Streamlit çalışma ortamında yürütülür, butona basma ve değer girme
simüle edilir. Streamlit kurulu değilse bu dosyadaki testler atlanır (skip).

AppTest dosya yükleme alanını (st.file_uploader) desteklemediği için yüklenen
dosya, testte st.file_uploader yerine konan küçük bir fonksiyonla verilir.
Geri kalan her şey (butonlar, kalibrasyon girişi, session_state, metrikler,
tablo, indirme butonları) gerçek Streamlit bileşenleridir.

Çalıştırmak için: pytest tests/test_presentation_apptest.py -v
"""

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.presentation_support import CALLS, FakeUpload, png_bytes  # noqa: E402

TIMEOUT = 30  # İlk çalıştırmada OpenCV/pandas yüklemesi zaman alabilir


# AppTest bu fonksiyonların kaynak kodunu ayrı bir betik olarak çalıştırır;
# bu yüzden ihtiyaç duydukları her şeyi kendi içlerinde içe aktarırlar.

def app_script(scenario):
    from src.presentation.app import run
    from tests.presentation_support import make_settings, make_use_case

    use_case = make_use_case(scenario)
    run(lambda: use_case, make_settings())


def missing_model_script():
    from src.presentation.app import run
    from tests.presentation_support import make_settings

    def missing():
        raise FileNotFoundError("weights")

    run(missing, make_settings())


@pytest.fixture
def upload(monkeypatch):
    """Testin yükleyeceği dosyayı tutar; st.file_uploader bunu döndürür."""
    holder = {"file": None}
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: holder["file"])
    CALLS["segment"] = 0
    return holder


def start(scenario="mixed"):
    at = AppTest.from_function(app_script, args=(scenario,), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def metrics(at):
    return {metric.label: metric.value for metric in at.metric}


def analyze(at):
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


# --------------------------------------------------------------------------

def test_initial_page(upload):
    at = start()

    assert at.title[0].value == "Cell Vision"
    assert at.info[0].value == "Upload an image to start."
    assert len(at.button) == 0
    assert at.sidebar.number_input[0].label == "Calibration (µm per pixel)"
    assert at.sidebar.number_input[0].value == 1.0


def test_upload_then_analyze(upload):
    upload["file"] = FakeUpload("embryo.png", png_bytes())
    at = start()

    assert at.button[0].label == "Analyze image"
    assert CALLS["segment"] == 0

    analyze(at)

    assert CALLS["segment"] == 1
    assert metrics(at) == {
        "Embryos measured": "0",
        "Cells measured": "1",
        "Excluded (border)": "1",
        "Avg. embryo area": "–",
        "Avg. cell area": "2,500.0 µm²",
    }
    table = at.dataframe[0].value
    assert list(table["Status"]) == ["Measured", "Excluded (touches border)"]
    assert len(at.get("download_button")) == 2


def test_result_survives_rerun(upload):
    upload["file"] = FakeUpload("embryo.png", png_bytes())
    at = analyze(start())

    at.run()  # Örn. indirme butonuna basıldıktan sonraki yeniden çalıştırma

    assert not at.exception
    assert CALLS["segment"] == 1
    assert len(at.metric) == 5


def test_calibration_change_requires_new_analysis(upload):
    upload["file"] = FakeUpload("embryo.png", png_bytes())
    at = analyze(start())

    at.sidebar.number_input[0].set_value(0.5).run()

    assert any("has changed" in info.value for info in at.info)
    assert len(at.metric) == 0

    analyze(at)
    assert metrics(at)["Avg. cell area"] == "625.0 µm²"  # 2500 px * 0.5²
    assert CALLS["segment"] == 2


def test_no_object_above_threshold_shows_error(upload):
    upload["file"] = FakeUpload("embryo.png", png_bytes())
    at = analyze(start("weak"))

    assert "at least 70% confidence" in at.error[0].value
    assert len(at.metric) == 0


def test_corrupted_file_shows_error(upload):
    upload["file"] = FakeUpload("broken.png", b"not an image")
    at = start()  # Önizleme sayfayı çökertmemeli

    assert "cannot be previewed" in at.warning[0].value

    analyze(at)
    assert "JPG or PNG" in at.error[0].value
    assert CALLS["segment"] == 0


def test_all_objects_on_border_shows_warning(upload):
    upload["file"] = FakeUpload("embryo.png", png_bytes())
    at = analyze(start("all_edge"))

    assert "touch the image border" in at.warning[0].value
    assert metrics(at)["Excluded (border)"] == "1"


def test_missing_model_shows_instructions(upload):
    at = AppTest.from_function(missing_model_script, default_timeout=TIMEOUT)
    at.run()

    assert not at.exception
    assert "best_model.pt" in at.error[0].value
