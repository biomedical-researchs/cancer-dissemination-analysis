"""Wiring for the ZebraLab Vision web UI.

Why this file exists:
    Like `composition_root.py` for the CLI, this is the single place where the
    web UI gets its concrete pieces:
        - the angiogenesis Use Case (built by the module's composition root,
          with the extra UI layer exporter switched on),
        - the sample catalog (`shared/data/xephir/*.tif`),
        - plain-dict <-> DTO conversion for the JSON API.
    `server.py` only speaks HTTP and calls the `AppService` defined here.

Run it from the repository root:
    venv/bin/python -m src.presentation.web            # http://127.0.0.1:8770
    venv/bin/python -m src.presentation.web --port 9000
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile

from src.application.dtos import MODES, AnalyzeSpecimenRequest
from src.application.use_cases.analyze_specimen import AnalyzeSpecimenUseCase
from src.infrastructure.specimen_summary_csv_exporter import SpecimenSummaryCsvExporter
from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO, ImageSourceDTO
from src.modules.angiogenesis.composition_root import (
    build_analyze_angiogenesis_use_case,
    resolve_default_checkpoint_path,
)
from src.modules.dissemination.application.dtos import DisseminationConfigDTO
from src.modules.dissemination.composition_root import build_analyze_dissemination_use_case
from src.presentation.web.server import ClientError, serve
from src.shared.infrastructure.loaders.tiff_image_loader import TiffImageLoader
from src.shared.infrastructure.segmenters.monai_anatomy_segmenter import MonaiAnatomySegmenter

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLES_DIR = REPO_ROOT / "shared" / "data" / "xephir"
OUTPUT_DIR = REPO_ROOT / "outputs" / "web"
STATIC_DIR = Path(__file__).resolve().parent / "static"
KEEP_RUNS = 40

# Friendly names and, where the image has a 200 µm scale bar, its calibration
# (µm per full-resolution pixel, measured from the bar length).
SAMPLE_INFO: dict[str, dict[str, Any]] = {
    "xephir_mdamb231_1dpi": {"label": "MDA-MB231 · day 1", "um_per_px": 2.2727},
    "xephir_mdamb231_2dpi": {"label": "MDA-MB231 · day 2", "um_per_px": 2.2727},
    "xephir_mdamb231_4dpi": {"label": "MDA-MB231 · day 4"},
    "xephir_b6bmsc2_4dpi": {"label": "B6BmSc2 · day 4"},
}
# Every stack in shared/data/xephir follows this order (see scripts/fetch_xephir_samples.py).
STACK_CHANNEL_NAMES = ["brightfield", "vessels", "tumor"]

_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")
_CONFIG_FIELDS = {f.name for f in dataclasses.fields(AnalysisConfigDTO)}
_DISSEM_FIELDS = {f.name for f in dataclasses.fields(DisseminationConfigDTO)}


def _to_uint8(channel: np.ndarray) -> np.ndarray:
    """Return an 8-bit view of a channel for display (stretch only non-8-bit data)."""
    arr = np.asarray(channel)
    if arr.dtype == np.uint8:
        return arr
    lo, hi = np.percentile(arr.astype(np.float32), [0.5, 99.8])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _channels_first(stack: np.ndarray) -> np.ndarray:
    """Return a stack as (C, H, W), accepting (H, W, C) too."""
    arr = np.squeeze(np.asarray(stack))
    if arr.ndim == 2:
        return arr[None]
    if arr.ndim == 3 and arr.shape[0] <= 8:
        return arr
    if arr.ndim == 3 and arr.shape[2] <= 8:
        return np.moveaxis(arr, 2, 0)
    raise ValueError(f"Unsupported stack shape: {arr.shape}")


class AppService:
    """Application-side handlers behind the HTTP endpoints."""

    def __init__(self, device: str | None = None) -> None:
        self._checkpoint = resolve_default_checkpoint_path()
        # One loader and one Model 1 for both modules (AnalyzeSpecimenUseCase).
        self._specimen = AnalyzeSpecimenUseCase(
            image_loader=TiffImageLoader(),
            anatomy_segmenter=MonaiAnatomySegmenter(checkpoint_path=self._checkpoint, device=device),
            angiogenesis_use_case=build_analyze_angiogenesis_use_case(
                device=device, enable_disk_export=True, export_ui_layers=True),
            dissemination_use_case=build_analyze_dissemination_use_case(
                device=device, enable_disk_export=True, export_ui_layers=True),
            summary_exporter=SpecimenSummaryCsvExporter(),
        )
        self._stack_cache: dict[str, np.ndarray] = {}
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- catalog ------------------------------------------------------------
    def _stack_path(self, sample_id: str) -> Path:
        if not _ID_RE.match(sample_id):
            raise ClientError("Invalid sample ID.")
        path = SAMPLES_DIR / f"{sample_id}.tif"
        if not path.is_file():
            raise FileNotFoundError(f"Sample not found: {sample_id}")
        return path

    def _stack(self, sample_id: str) -> np.ndarray:
        if sample_id not in self._stack_cache:
            self._stack_cache[sample_id] = _channels_first(
                tifffile.imread(str(self._stack_path(sample_id)))
            )
        return self._stack_cache[sample_id]

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine": "python",
            "model1": self._checkpoint.is_file(),
            "modules": {"angiogenesis": True, "dissemination": True},
        }

    def list_samples(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(SAMPLES_DIR.glob("*.tif")):
            sid = path.stem
            stack = self._stack(sid)
            n, h, w = stack.shape
            info = SAMPLE_INFO.get(sid, {})
            out.append({
                "id": sid,
                "label": info.get("label", sid),
                "width": int(w),
                "height": int(h),
                "channels": [f"/api/samples/{sid}/channels/{i}.png" for i in range(n)],
                "channelNames": STACK_CHANNEL_NAMES[:n] if n <= 3 else [f"kanal {i}" for i in range(n)],
                "map": {"bf": 0, "vessel": 1 if n > 1 else None, "tumor": 2 if n > 2 else None},
                "umPerPx": info.get("um_per_px"),
                "source": f"shared/data/xephir/{path.name}",
            })
        return out

    def channel_png(self, sample_id: str, index: int) -> bytes:
        stack = self._stack(sample_id)
        if not 0 <= index < stack.shape[0]:
            raise IndexError(index)
        ok, buf = cv2.imencode(".png", _to_uint8(stack[index]))
        if not ok:
            raise ValueError("Could not encode PNG.")
        return buf.tobytes()

    # --- analysis -------------------------------------------------------------
    @staticmethod
    def _channel(value: Any, name: str) -> int | None:
        if value is None or value == "none":
            return None
        try:
            idx = int(value)
        except (TypeError, ValueError) as exc:
            raise ClientError(f"{name} channel is not valid.") from exc
        if idx < 0:
            raise ClientError(f"{name} channel is not valid.")
        return idx

    @staticmethod
    def _build_config(cls, fields: set[str], raw: Any):
        raw = raw or {}
        if not isinstance(raw, dict):
            raise ClientError("config must be an object.")
        unknown = set(raw) - fields
        if unknown:
            raise ClientError(f"Unknown setting: {', '.join(sorted(unknown))}")
        try:
            return cls(**raw)
        except (TypeError, ValueError) as exc:
            raise ClientError(f"Setting error: {exc}") from exc

    def _config(self, raw: Any) -> AnalysisConfigDTO:
        return self._build_config(AnalysisConfigDTO, _CONFIG_FIELDS, raw)

    def _source_from_upload(self, upload: dict[str, Any], run_dir: Path, ch: dict[str, int | None]) -> ImageSourceDTO:
        images = upload.get("channels")
        if not isinstance(images, list) or not images:
            raise ClientError("The uploaded image has no channels.")
        in_dir = run_dir / "input"
        in_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for i, data_url in enumerate(images[:8]):
            if not isinstance(data_url, str) or "," not in data_url:
                raise ClientError("Could not read the channel data.")
            raw = base64.b64decode(data_url.split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ClientError(f"Could not decode channel {i}.")
            p = in_dir / f"ch{i}.png"
            cv2.imwrite(str(p), img)
            paths.append(p)

        def pick(idx: int | None) -> Path | None:
            if idx is None:
                return None
            if idx >= len(paths):
                raise ClientError(f"Channel {idx} is not in the uploaded image.")
            return paths[idx]

        return ImageSourceDTO(
            brightfield_path=pick(ch["brightfield"]),
            vasculature_path=pick(ch["vasculature"]),
            tumor_path=pick(ch["tumor"]),
        )

    def _prune_runs(self) -> None:
        runs_dir = OUTPUT_DIR / "runs"
        if not runs_dir.is_dir():
            return
        runs = sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for old in runs[:-KEEP_RUNS]:
            shutil.rmtree(old, ignore_errors=True)

    def _channels(self, payload: dict[str, Any]) -> dict[str, int | None]:
        ch_raw = payload.get("channels") or {}
        ch = {
            "brightfield": self._channel(ch_raw.get("brightfield", 0), "Brightfield"),
            "vasculature": self._channel(ch_raw.get("vasculature", 1), "Vessel"),
            "tumor": self._channel(ch_raw.get("tumor", 2), "Tumor"),
        }
        if ch["brightfield"] is None:
            raise ClientError("Model 1 needs a brightfield channel.")
        if ch["vasculature"] is None and ch["tumor"] is None:
            raise ClientError("At least one fluorescence channel (vessel or tumor) is needed.")
        used = [v for v in ch.values() if v is not None]
        if len(used) != len(set(used)):
            raise ClientError("The same channel is used more than once.")
        return ch

    @staticmethod
    def _check_mode(mode: str, ch: dict[str, int | None]) -> None:
        if mode == "angiogenesis" and ch["vasculature"] is None:
            raise ClientError("The vessel analysis needs a vessel channel.")
        if mode == "dissemination" and ch["tumor"] is None:
            raise ClientError("The spread analysis needs a tumor channel.")

    def _check_channel_range(self, sample_id: str, ch: dict[str, int | None]) -> None:
        n = int(self._stack(sample_id).shape[0])
        names = {"brightfield": "Brightfield", "vasculature": "Vessel", "tumor": "Tumor"}
        for key, idx in ch.items():
            if idx is not None and idx >= n:
                raise ClientError(
                    f"{names[key]}: Channel {idx} is not in this image; "
                    f"the image has {n} channels (Channel 0–{n - 1})."
                )

    def _run(self, payload: dict[str, Any], mode: str, angio_cfg: AnalysisConfigDTO,
             dissem_cfg: DisseminationConfigDTO, pixel_size_um: float | None):
        ch = self._channels(payload)
        self._check_mode(mode, ch)
        if not payload.get("upload"):
            self._check_channel_range(str(payload.get("sample_id") or ""), ch)
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        run_dir = OUTPUT_DIR / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if payload.get("upload"):
            upload = payload["upload"]
            fish_id = str(upload.get("id") or "yuklenen")
            source = self._source_from_upload(upload, run_dir, ch)
        else:
            fish_id = str(payload.get("sample_id") or "")
            source = ImageSourceDTO(
                stack_path=self._stack_path(fish_id),
                brightfield_channel=ch["brightfield"],
                vasculature_channel=ch["vasculature"],
                tumor_channel=ch["tumor"],
            )
        started = time.perf_counter()
        try:
            response = self._specimen.execute(AnalyzeSpecimenRequest(
                fish_id=fish_id, image_source=source, mode=mode,
                angiogenesis_config=angio_cfg, dissemination_config=dissem_cfg,
                pixel_size_um=pixel_size_um, output_dir=run_dir,
            ))
        except (ValueError, IndexError) as exc:
            raise ClientError(f"Analysis failed: {exc}") from exc
        elapsed = time.perf_counter() - started
        self._prune_runs()

        def url(p: Path | None) -> str | None:
            return f"/api/runs/{run_id}/{p.relative_to(run_dir).as_posix()}" if p else None

        return response, run_id, url, elapsed

    @staticmethod
    def _angio_json(r, url) -> dict[str, Any]:
        art = r.artifacts
        return {
            "fish_id": r.fish_id,
            "has_tumor_channel": r.has_tumor_channel,
            "image_shape": list(r.image_shape),
            "areas_px": {
                "whole_fish": r.whole_fish_area_px, "body": r.body_area_px, "yolk": r.yolk_area_px,
                "roi": r.roi_area_px, "vessel_roi": r.vessel_roi_area_px, "tumor_roi": r.tumor_roi_area_px,
            },
            "roi_dilation_radius_px": r.roi_dilation_radius_px,
            "metrics": dataclasses.asdict(r.metrics),
            "warnings": list(r.warnings),
            "layers": {name: url(p) for name, p in art.layer_paths.items()},
            "csv_url": url(art.csv_path),
            "qa_overlay_url": url(art.overlay_png_path),
        }

    @staticmethod
    def _dissem_json(r, url) -> dict[str, Any]:
        art = r.artifacts
        return {
            "fish_id": r.fish_id,
            "image_shape": list(r.image_shape),
            "areas_px": {
                "whole_fish": r.whole_fish_area_px, "yolk": r.yolk_area_px,
                "primary_zone": r.primary_zone_area_px, "tumor": r.tumor_area_px,
            },
            "primary_zone_dilation_radius_px": r.primary_zone_dilation_radius_px,
            "injection_center_rc": list(r.injection_center_rc) if r.injection_center_rc else None,
            "crosstalk_coefficient": r.crosstalk_coefficient,
            "metrics": dataclasses.asdict(r.metrics),
            "warnings": list(r.warnings),
            "layers": {name: url(p) for name, p in art.layer_paths.items()},
            "csv_url": url(art.csv_path),
            "qa_overlay_url": url(art.overlay_png_path),
        }

    def analyze_specimen(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run both modules (or one) on one fish with a single Model 1 pass."""
        mode = str(payload.get("mode") or "both")
        if mode not in MODES:
            raise ClientError(f"Invalid mode: {mode}")
        angio_cfg = self._build_config(AnalysisConfigDTO, _CONFIG_FIELDS, payload.get("angiogenesis"))
        dissem_cfg = self._build_config(DisseminationConfigDTO, _DISSEM_FIELDS, payload.get("dissemination"))
        px = payload.get("pixel_size_um")
        if px is not None:
            try:
                px = float(px)
            except (TypeError, ValueError) as exc:
                raise ClientError("pixel_size_um must be a number.") from exc
            if px <= 0:
                raise ClientError("pixel_size_um must be above 0.")
        r, run_id, url, elapsed = self._run(payload, mode, angio_cfg, dissem_cfg, px)
        return {
            "run_id": run_id,
            "fish_id": r.fish_id,
            "image_shape": list(r.image_shape),
            "modules_run": list(r.modules_run),
            "notes": list(r.notes),
            "angiogenesis": self._angio_json(r.angiogenesis, url) if r.angiogenesis else None,
            "dissemination": self._dissem_json(r.dissemination, url) if r.dissemination else None,
            "summary_csv_url": url(r.summary_csv_path),
            "elapsed_s": round(elapsed, 2),
        }

    def analyze_angiogenesis(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Angiogenesis only (kept for the original API and its tests)."""
        ch = self._channels(payload)
        if ch["vasculature"] is None:
            raise ClientError("The vessel analysis needs a vessel channel.")
        config = self._config(payload.get("config"))
        r, run_id, url, elapsed = self._run(payload, "angiogenesis", config, DisseminationConfigDTO(), None)
        out = self._angio_json(r.angiogenesis, url)
        out.update({"run_id": run_id, "config": dataclasses.asdict(config), "elapsed_s": round(elapsed, 2)})
        return out

    def run_file(self, run_id: str, rel_path: str) -> Path:
        if not _ID_RE.match(run_id):
            raise FileNotFoundError(run_id)
        run_dir = (OUTPUT_DIR / "runs" / run_id).resolve()
        target = (run_dir / rel_path).resolve()
        if run_dir not in target.parents:
            raise FileNotFoundError(rel_path)
        return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="zebralab-web", description="ZebraLab Vision web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--device", default=None, help="cpu, mps or cuda (default: auto)")
    args = parser.parse_args(argv)
    serve(AppService(device=args.device), STATIC_DIR, args.host, args.port)
    return 0
