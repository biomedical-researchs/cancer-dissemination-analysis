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

from src.modules.angiogenesis.application.dtos import (
    AnalysisConfigDTO,
    AnalyzeAngiogenesisRequest,
    ImageSourceDTO,
)
from src.modules.angiogenesis.composition_root import (
    build_analyze_angiogenesis_use_case,
    resolve_default_checkpoint_path,
)
from src.presentation.web.server import ClientError, serve

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLES_DIR = REPO_ROOT / "shared" / "data" / "xephir"
OUTPUT_DIR = REPO_ROOT / "outputs" / "web"
STATIC_DIR = Path(__file__).resolve().parent / "static"
KEEP_RUNS = 40

# Friendly names and, where the image has a 200 µm scale bar, its calibration
# (µm per full-resolution pixel, measured from the bar length).
SAMPLE_INFO: dict[str, dict[str, Any]] = {
    "xephir_mdamb231_1dpi": {"label": "MDA-MB231 · 1. gün", "um_per_px": 2.2727},
    "xephir_mdamb231_2dpi": {"label": "MDA-MB231 · 2. gün", "um_per_px": 2.2727},
    "xephir_mdamb231_4dpi": {"label": "MDA-MB231 · 4. gün"},
    "xephir_b6bmsc2_4dpi": {"label": "B6BmSc2 · 4. gün"},
}
# Every stack in shared/data/xephir follows this order (see scripts/fetch_xephir_samples.py).
STACK_CHANNEL_NAMES = ["normal ışık", "damar", "tümör"]

_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")
_CONFIG_FIELDS = {f.name for f in dataclasses.fields(AnalysisConfigDTO)}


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
    raise ValueError(f"Desteklenmeyen yığın şekli: {arr.shape}")


class AppService:
    """Application-side handlers behind the HTTP endpoints."""

    def __init__(self, device: str | None = None) -> None:
        self._checkpoint = resolve_default_checkpoint_path()
        self._use_case = build_analyze_angiogenesis_use_case(
            device=device,
            enable_disk_export=True,
            export_ui_layers=True,
        )
        self._stack_cache: dict[str, np.ndarray] = {}
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- catalog ------------------------------------------------------------
    def _stack_path(self, sample_id: str) -> Path:
        if not _ID_RE.match(sample_id):
            raise ClientError("Geçersiz örnek kimliği.")
        path = SAMPLES_DIR / f"{sample_id}.tif"
        if not path.is_file():
            raise FileNotFoundError(f"Örnek bulunamadı: {sample_id}")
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
            "modules": {"angiogenesis": True, "dissemination": False},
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
            raise ValueError("PNG kodlanamadı.")
        return buf.tobytes()

    # --- analysis -------------------------------------------------------------
    @staticmethod
    def _channel(value: Any, name: str) -> int | None:
        if value is None or value == "none":
            return None
        try:
            idx = int(value)
        except (TypeError, ValueError) as exc:
            raise ClientError(f"{name} kanalı geçersiz.") from exc
        if idx < 0:
            raise ClientError(f"{name} kanalı geçersiz.")
        return idx

    def _config(self, raw: Any) -> AnalysisConfigDTO:
        raw = raw or {}
        if not isinstance(raw, dict):
            raise ClientError("config bir nesne olmalı.")
        unknown = set(raw) - _CONFIG_FIELDS
        if unknown:
            raise ClientError(f"Bilinmeyen parametre: {', '.join(sorted(unknown))}")
        try:
            return AnalysisConfigDTO(**raw)
        except (TypeError, ValueError) as exc:
            raise ClientError(f"Parametre hatası: {exc}") from exc

    def _source_from_upload(self, upload: dict[str, Any], run_dir: Path, ch: dict[str, int | None]) -> ImageSourceDTO:
        images = upload.get("channels")
        if not isinstance(images, list) or not images:
            raise ClientError("Yüklenen görüntüde kanal yok.")
        in_dir = run_dir / "input"
        in_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for i, data_url in enumerate(images[:8]):
            if not isinstance(data_url, str) or "," not in data_url:
                raise ClientError("Kanal verisi okunamadı.")
            raw = base64.b64decode(data_url.split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ClientError(f"Kanal {i} çözülemedi.")
            p = in_dir / f"ch{i}.png"
            cv2.imwrite(str(p), img)
            paths.append(p)

        def pick(idx: int | None) -> Path | None:
            if idx is None:
                return None
            if idx >= len(paths):
                raise ClientError(f"Kanal {idx} yüklenen görüntüde yok.")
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

    def analyze_angiogenesis(self, payload: dict[str, Any]) -> dict[str, Any]:
        ch_raw = payload.get("channels") or {}
        ch = {
            "brightfield": self._channel(ch_raw.get("brightfield", 0), "Normal ışık"),
            "vasculature": self._channel(ch_raw.get("vasculature", 1), "Damar"),
            "tumor": self._channel(ch_raw.get("tumor", 2), "Tümör"),
        }
        if ch["brightfield"] is None:
            raise ClientError("Model 1 için normal ışık kanalı zorunlu.")
        if ch["vasculature"] is None:
            raise ClientError("Damarlanma analizi için damar kanalı zorunlu.")
        used = [v for v in ch.values() if v is not None]
        if len(used) != len(set(used)):
            raise ClientError("Aynı kanal birden fazla satırda seçilmiş.")
        config = self._config(payload.get("config"))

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
        response = self._use_case.execute(
            AnalyzeAngiogenesisRequest(
                fish_id=fish_id, image_source=source, config=config, output_dir=run_dir
            )
        )
        elapsed = time.perf_counter() - started
        self._prune_runs()

        def url(p: Path | None) -> str | None:
            return f"/api/runs/{run_id}/{p.relative_to(run_dir).as_posix()}" if p else None

        art = response.artifacts
        return {
            "run_id": run_id,
            "fish_id": response.fish_id,
            "has_tumor_channel": response.has_tumor_channel,
            "image_shape": list(response.image_shape),
            "areas_px": {
                "whole_fish": response.whole_fish_area_px,
                "body": response.body_area_px,
                "yolk": response.yolk_area_px,
                "roi": response.roi_area_px,
                "vessel_roi": response.vessel_roi_area_px,
                "tumor_roi": response.tumor_roi_area_px,
            },
            "roi_dilation_radius_px": response.roi_dilation_radius_px,
            "metrics": dataclasses.asdict(response.metrics),
            "config": dataclasses.asdict(config),
            "warnings": list(response.warnings),
            "layers": {name: url(p) for name, p in art.layer_paths.items()},
            "csv_url": url(art.csv_path),
            "qa_overlay_url": url(art.overlay_png_path),
            "elapsed_s": round(elapsed, 2),
        }

    def run_file(self, run_id: str, rel_path: str) -> Path:
        if not _ID_RE.match(run_id):
            raise FileNotFoundError(run_id)
        run_dir = (OUTPUT_DIR / "runs" / run_id).resolve()
        target = (run_dir / rel_path).resolve()
        if run_dir not in target.parents:
            raise FileNotFoundError(rel_path)
        return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="zebralab-web", description="ZebraLab Vision web arayüzü")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--device", default=None, help="cpu, mps veya cuda (varsayılan: otomatik)")
    args = parser.parse_args(argv)
    serve(AppService(device=args.device), STATIC_DIR, args.host, args.port)
    return 0
