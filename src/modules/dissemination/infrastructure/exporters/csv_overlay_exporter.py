"""CSV table and 3-panel visual QA overlay exporter for dissemination.

For every fish it:
    1. Updates `dissemination_metrics.csv` in `output_dir` (one row per fish_id).
    2. Saves `<fish_id>_dissemination_qa.png` with three panels:
       - Panel 1: Brightfield + body/yolk outline + primary zone
       - Panel 2: Tumor channel + primary tumor (orange) + disseminated foci (red)
       - Panel 3: Distances from the injection center to each focus
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from src.modules.dissemination.application.dtos import (
    DisseminationExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.dissemination.application.interfaces.result_exporter import (
    DisseminationResultExporterInterface,
)


def _fmt(value: float | None, digits: int) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _safe_id(fish_id: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in fish_id)


def _normalize(channel: np.ndarray) -> np.ndarray:
    arr = np.asarray(channel, dtype=np.float32)
    lo, hi = np.percentile(arr, [1.0, 99.5])
    if hi <= lo:
        hi = float(arr.max()) or 1.0
        lo = 0.0
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _outline(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~ndimage.binary_erosion(mask, iterations=1, border_value=0)


class CsvOverlayExporter(DisseminationResultExporterInterface):
    """Write metric CSV rows and 3-panel QA PNG figures."""

    CSV_COLUMNS: tuple[str, ...] = (
        "fish_id",
        "image_height",
        "image_width",
        "whole_fish_area_px",
        "yolk_area_px",
        "primary_zone_area_px",
        "primary_zone_dilation_radius_px",
        "tumor_area_px",
        "primary_tumor_area_px",
        "disseminated_cell_count",
        "has_dissemination",
        "dissemination_status",
        "disseminated_area_px",
        "disseminated_area_um2",
        "disseminated_to_primary_ratio",
        "mean_dissemination_distance_px",
        "max_dissemination_distance_px",
        "mean_dissemination_distance_um",
        "max_dissemination_distance_um",
        "injection_center_source",
        "vessel_crosstalk_coefficient",
        "warnings",
    )

    def __init__(
        self,
        default_output_dir: Path | str | None = None,
        csv_filename: str = "dissemination_metrics.csv",
    ) -> None:
        self._default_output_dir = Path(default_output_dir) if default_output_dir else None
        self._csv_filename = csv_filename

    # --- CSV --------------------------------------------------------------
    def _row(self, b: DisseminationExportBundleDTO) -> dict[str, str]:
        h, w = b.fish_image.shape
        m = b.metrics
        return {
            "fish_id": b.request.fish_id,
            "image_height": str(h),
            "image_width": str(w),
            "whole_fish_area_px": str(b.anatomy.whole_fish_area_px),
            "yolk_area_px": str(b.anatomy.yolk_area_px),
            "primary_zone_area_px": str(b.primary_zone.area_px),
            "primary_zone_dilation_radius_px": str(b.primary_zone.dilation_radius_px),
            "tumor_area_px": str(int(np.count_nonzero(b.tumor_mask))),
            "primary_tumor_area_px": str(m.primary_tumor_area_px),
            "disseminated_cell_count": str(m.disseminated_cell_count),
            "has_dissemination": str(m.has_dissemination),
            "dissemination_status": m.dissemination_status,
            "disseminated_area_px": str(m.disseminated_area_px),
            "disseminated_area_um2": _fmt(m.disseminated_area_um2, 2),
            "disseminated_to_primary_ratio": _fmt(m.disseminated_to_primary_ratio, 6),
            "mean_dissemination_distance_px": _fmt(m.mean_dissemination_distance_px, 2),
            "max_dissemination_distance_px": _fmt(m.max_dissemination_distance_px, 2),
            "mean_dissemination_distance_um": _fmt(m.mean_dissemination_distance_um, 2),
            "max_dissemination_distance_um": _fmt(m.max_dissemination_distance_um, 2),
            "injection_center_source": b.result.injection_center_source,
            "vessel_crosstalk_coefficient": f"{b.crosstalk_coefficient:.4f}",
            "warnings": " | ".join(b.warnings),
        }

    def _upsert(self, path: Path, row: dict[str, str]) -> None:
        rows: list[dict[str, str]] = []
        if path.is_file():
            with path.open("r", encoding="utf-8", newline="") as fh:
                rows = [dict(r) for r in csv.DictReader(fh)]
        for i, existing in enumerate(rows):
            if existing.get("fish_id") == row["fish_id"]:
                rows[i] = row
                break
        else:
            rows.append(row)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.CSV_COLUMNS))
            writer.writeheader()
            for r in rows:
                writer.writerow({c: r.get(c, "") for c in self.CSV_COLUMNS})

    # --- QA overlay --------------------------------------------------------
    @staticmethod
    def _crop(mask: np.ndarray, pad: int = 20) -> tuple[slice, slice]:
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return slice(None), slice(None)
        h, w = mask.shape
        return (slice(max(0, rows.min() - pad), min(h, rows.max() + pad + 1)),
                slice(max(0, cols.min() - pad), min(w, cols.max() + pad + 1)))

    def _render(self, b: DisseminationExportBundleDTO, png: Path) -> None:
        img = b.fish_image
        res = b.result
        m = b.metrics
        ys, xs = self._crop(b.anatomy.whole_fish_mask)
        oy, ox = (ys.start or 0), (xs.start or 0)

        bf = _normalize(img.brightfield)[ys, xs]
        tum = _normalize(img.tumor)[ys, xs]
        body_line = _outline(b.anatomy.whole_fish_mask)[ys, xs]
        yolk_line = _outline(b.anatomy.yolk_mask)[ys, xs]
        zone_line = _outline(b.primary_zone.mask)[ys, xs]

        fig, axes = plt.subplots(3, 1, figsize=(12, 10), facecolor="#111111")
        for ax in axes:
            ax.set_axis_off()
            ax.set_facecolor("#111111")

        # Panel 1: anatomy and primary zone.
        rgb = np.dstack([bf] * 3)
        rgb[body_line] = (0.22, 0.74, 0.97)
        rgb[yolk_line] = (0.96, 0.62, 0.04)
        rgb[zone_line] = (1.0, 1.0, 1.0)
        axes[0].imshow(rgb)
        axes[0].set_title(
            f"{b.request.fish_id} · body (cyan), yolk (amber), primary zone +"
            f"{b.primary_zone.expansion_ratio:.0%} (white)", color="white", fontsize=10)

        # Panel 2: primary tumor and disseminated foci.
        rgb2 = np.dstack([tum * 0.6] * 3)
        rgb2[res.primary_tumor_mask[ys, xs]] = (1.0, 0.6, 0.1)
        rgb2[res.disseminated_mask[ys, xs]] = (1.0, 0.15, 0.15)
        rgb2[zone_line] = (0.8, 0.8, 0.8)
        axes[1].imshow(rgb2)
        for f in res.foci:
            axes[1].add_patch(plt.Circle((f.centroid_rc[1] - ox, f.centroid_rc[0] - oy),
                                         radius=max(5.0, np.sqrt(f.area_px) + 3), fill=False,
                                         edgecolor="#FCA5A5", linewidth=0.8))
        axes[1].set_title(
            f"Primary tumor (orange) {m.primary_tumor_area_px} px · disseminated foci (red) "
            f"{m.disseminated_cell_count} · status: {m.dissemination_status} · "
            f"vessel bleed-through removed k={b.crosstalk_coefficient:.2f}",
            color="white", fontsize=10)

        # Panel 3: distances.
        axes[2].imshow(np.dstack([bf * 0.5] * 3))
        center = res.injection_center_rc
        if center is not None:
            cy, cx = center[0] - oy, center[1] - ox
            far = max(res.foci, key=lambda f: f.distance_px) if res.foci else None
            for f in res.foci:
                is_far = f is far
                axes[2].plot([cx, f.centroid_rc[1] - ox], [cy, f.centroid_rc[0] - oy],
                             color="#FACC15" if is_far else "#FCA5A5",
                             linewidth=1.4 if is_far else 0.6, alpha=0.9)
                axes[2].plot(f.centroid_rc[1] - ox, f.centroid_rc[0] - oy, "o",
                             color="#EF4444", markersize=3)
            axes[2].plot(cx, cy, "*", color="#F59E0B", markersize=14)
        unit = "µm" if m.mean_dissemination_distance_um is not None else "px"
        mean_v = m.mean_dissemination_distance_um if unit == "µm" else m.mean_dissemination_distance_px
        max_v = m.max_dissemination_distance_um if unit == "µm" else m.max_dissemination_distance_px
        ratio = "—" if m.disseminated_to_primary_ratio is None else f"{m.disseminated_to_primary_ratio:.3f}"
        axes[2].set_title(
            f"Injection center (★, {res.injection_center_source}) · mean {_fmt(mean_v, 1) or '—'} {unit}"
            f" · max {_fmt(max_v, 1) or '—'} {unit} (yellow) · disseminated/primary area {ratio}",
            color="white", fontsize=10)

        fig.tight_layout()
        fig.savefig(str(png), dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)

    def export(self, bundle: DisseminationExportBundleDTO) -> ExportArtifactsDTO:
        out_raw = bundle.request.output_dir or self._default_output_dir
        if out_raw is None:
            return ExportArtifactsDTO()
        out = Path(out_raw)
        out.mkdir(parents=True, exist_ok=True)
        csv_path = out / self._csv_filename
        self._upsert(csv_path, self._row(bundle))
        png_path = out / f"{_safe_id(bundle.request.fish_id)}_dissemination_qa.png"
        self._render(bundle, png_path)
        return ExportArtifactsDTO(csv_path=csv_path, overlay_png_path=png_path)
