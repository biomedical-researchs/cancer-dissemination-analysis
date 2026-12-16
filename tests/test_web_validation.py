"""Web service turns channel and mode mistakes into clear 400 errors (no Model 1 needed)."""

from __future__ import annotations

import pytest

from src.presentation.web.app import SAMPLES_DIR, AppService
from src.presentation.web.server import ClientError

SAMPLE = "xephir_mdamb231_2dpi"
pytestmark = pytest.mark.skipif(not (SAMPLES_DIR / f"{SAMPLE}.tif").is_file(), reason="sample stack missing")


@pytest.fixture(scope="module")
def service():
    return AppService(device="cpu")      # Model 1 loads lazily; these tests never reach it


def _payload(**over):
    p = {"sample_id": SAMPLE, "channels": {"brightfield": 0, "vasculature": 1, "tumor": 2}}
    p.update(over)
    return p


def test_channel_index_out_of_range_is_a_client_error(service):
    with pytest.raises(ClientError, match="Channel 5 is not in this image; the image has 3 channels"):
        service.analyze_specimen(_payload(channels={"brightfield": 0, "vasculature": 1, "tumor": 5}))


@pytest.mark.parametrize("mode, channels, text", [
    ("angiogenesis", {"brightfield": 0, "vasculature": None, "tumor": 2}, "needs a vessel channel"),
    ("dissemination", {"brightfield": 0, "vasculature": 1, "tumor": None}, "needs a tumor channel"),
])
def test_mode_without_its_channel_is_a_turkish_client_error(service, mode, channels, text):
    with pytest.raises(ClientError, match=text):
        service.analyze_specimen(_payload(mode=mode, channels=channels))


def test_duplicate_channels_and_missing_brightfield(service):
    with pytest.raises(ClientError, match="same channel"):
        service.analyze_specimen(_payload(channels={"brightfield": 0, "vasculature": 1, "tumor": 1}))
    with pytest.raises(ClientError, match="brightfield"):
        service.analyze_specimen(_payload(channels={"brightfield": None, "vasculature": 1, "tumor": 2}))
