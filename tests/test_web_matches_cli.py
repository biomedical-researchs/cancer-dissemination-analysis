"""End-to-end check: the web UI path gives exactly the same results as the CLI.

The web API (`src/presentation/web/app.py`) turns a JSON payload into DTOs and
runs the angiogenesis Use Case. This test runs the real pipeline (Model 1 +
Sato + vessel_metrics) both ways on every stack in `shared/data/xephir` and
compares the full-precision results, the CSV rows and the mask layers.

It needs torch, monai and `shared/models/model1_best.pt`, so it is skipped in
the lightweight CI job. Run it locally:

    venv/bin/python -m pytest tests/test_web_matches_cli.py -v
"""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("monai")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from src.modules.angiogenesis.composition_root import (  # noqa: E402
    build_analyze_angiogenesis_use_case,
    resolve_default_checkpoint_path,
)
from src.modules.angiogenesis.presentation.cli import run_cli  # noqa: E402
from src.presentation.web import app as web_app  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
XEPHIR = REPO / "shared" / "data" / "xephir"
STACKS = sorted(p.stem for p in XEPHIR.glob("*.tif"))

if not resolve_default_checkpoint_path().is_file() or not STACKS:
    pytest.skip("Model 1 checkpoint or xephir stacks missing", allow_module_level=True)

AREA_FIELDS = {
    "whole_fish": "whole_fish_area_px",
    "body": "body_area_px",
    "yolk": "yolk_area_px",
    "roi": "roi_area_px",
    "vessel_roi": "vessel_roi_area_px",
    "tumor_roi": "tumor_roi_area_px",
}


def _payload(sample_id: str, tumor: int | None = 2, **config) -> dict:
    return {
        "sample_id": sample_id,
        "channels": {"brightfield": 0, "vasculature": 1, "tumor": tumor},
        "config": config,
    }


def _assert_same(web: dict, cli) -> None:
    """Every metric and area must be identical (no tolerance)."""
    assert web["fish_id"] == cli.fish_id
    assert web["has_tumor_channel"] == cli.has_tumor_channel
    assert tuple(web["image_shape"]) == cli.image_shape
    assert web["metrics"] == dataclasses.asdict(cli.metrics)
    for key, field in AREA_FIELDS.items():
        assert web["areas_px"][key] == getattr(cli, field), key
    assert web["roi_dilation_radius_px"] == cli.roi_dilation_radius_px
    assert tuple(web["warnings"]) == cli.warnings


def _csv_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["fish_id"]: row for row in csv.DictReader(fh)}


def _run_file(url: str) -> Path:
    _, _, rest = url.partition("/api/runs/")
    run_id, _, rel = rest.partition("/")
    return web_app.OUTPUT_DIR / "runs" / run_id / rel


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    out = tmp_path_factory.mktemp("web_out")
    original = web_app.OUTPUT_DIR
    web_app.OUTPUT_DIR = out          # keep test runs out of outputs/web
    try:
        yield web_app.AppService(device="cpu")
    finally:
        web_app.OUTPUT_DIR = original


@pytest.fixture(scope="module")
def cli_default(tmp_path_factory):
    """The exact CLI command from docs/ANGIOGENESIS_ARCHITECTURE.md, all stacks."""
    out = tmp_path_factory.mktemp("cli_out")
    use_case = build_analyze_angiogenesis_use_case(device="cpu", enable_disk_export=True)
    responses = run_cli(use_case, ["--input-dir", str(XEPHIR), "--output-dir", str(out)])
    return {r.fish_id: r for r in responses}, out / "angiogenesis_metrics.csv"


@pytest.fixture(scope="module")
def web_default(service):
    return {sid: service.analyze_angiogenesis(_payload(sid)) for sid in STACKS}


@pytest.mark.parametrize("sample_id", STACKS)
def test_web_matches_cli_on_every_stack(sample_id, web_default, cli_default):
    _assert_same(web_default[sample_id], cli_default[0][sample_id])


@pytest.mark.parametrize("sample_id", STACKS)
def test_web_csv_row_is_identical_to_cli_csv_row(sample_id, web_default, cli_default):
    web_csv = _run_file(web_default[sample_id]["csv_url"])
    assert _csv_rows(web_csv)[sample_id] == _csv_rows(cli_default[1])[sample_id]


@pytest.mark.parametrize("sample_id", STACKS)
def test_mask_layers_agree_with_reported_areas(sample_id, web_default):
    web = web_default[sample_id]
    layers = web["layers"]
    expected_shape = tuple(web["image_shape"])

    def count(name: str) -> int:
        img = cv2.imread(str(_run_file(layers[name])), cv2.IMREAD_GRAYSCALE)
        assert img.shape == expected_shape
        return int(np.count_nonzero(img))

    assert count("body") == web["areas_px"]["body"]
    assert count("yolk") == web["areas_px"]["yolk"]
    assert count("roi") == web["areas_px"]["roi"]
    assert count("vessels_roi") == web["areas_px"]["vessel_roi"]
    if web["has_tumor_channel"]:
        assert count("tumor_roi") == web["areas_px"]["tumor_roi"]


@pytest.mark.parametrize("sample_id", STACKS)
def test_channel_previews_are_the_raw_tif_channels(sample_id, service):
    """The images the browser shows are byte-for-byte the TIF channels."""
    stack = tifffile.imread(str(XEPHIR / f"{sample_id}.tif"))
    for i in range(stack.shape[0]):
        png = service.channel_png(sample_id, i)
        decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(decoded, stack[i])


def test_repeated_runs_are_deterministic(service, web_default):
    sid = STACKS[-1]
    again = service.analyze_angiogenesis(_payload(sid))
    assert again["metrics"] == web_default[sid]["metrics"]
    for name in ("vessels_roi", "skeleton", "contact"):
        a = cv2.imread(str(_run_file(again["layers"][name])), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(_run_file(web_default[sid]["layers"][name])), cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(a, b), name


def test_ui_parameters_reach_the_pipeline_like_cli_flags(service, tmp_path):
    """Non-default parameters from the UI give the same result as the CLI flags."""
    sid = "xephir_mdamb231_1dpi" if "xephir_mdamb231_1dpi" in STACKS else STACKS[0]
    web = service.analyze_angiogenesis(_payload(
        sid,
        yolk_expansion_ratio=0.5, clip_roi_to_body=False, pixel_size_um=2.2727,
        border_exclusion_px=4, tumor_direction_angle_deg=45.0,
        max_tumor_sprout_distance_px=90.0, contact_margin_px=3,
    ))
    cli = run_cli(
        build_analyze_angiogenesis_use_case(device="cpu", enable_disk_export=False),
        ["--stack", str(XEPHIR / f"{sid}.tif"), "--yolk-expansion-ratio", "0.5",
         "--no-clip-to-body", "--pixel-size-um", "2.2727", "--border-exclusion-px", "4",
         "--tumor-angle-deg", "45", "--max-tumor-sprout-distance-px", "90",
         "--contact-margin-px", "3"],
    )[0]
    _assert_same(web, cli)
    m = web["metrics"]
    assert m["total_vessel_length_um"] == pytest.approx(m["total_vessel_length_px"] * 2.2727)


def test_healthy_control_mode_matches_cli_no_tumor(service):
    sid = STACKS[0]
    web = service.analyze_angiogenesis(_payload(sid, tumor=None))
    cli = run_cli(
        build_analyze_angiogenesis_use_case(device="cpu", enable_disk_export=False),
        ["--stack", str(XEPHIR / f"{sid}.tif"), "--no-tumor"],
    )[0]
    _assert_same(web, cli)
    assert web["has_tumor_channel"] is False
    assert web["metrics"]["tumor_vessel_contact_ratio"] is None
    assert web["metrics"]["tumor_directed_sprout_count"] is None
