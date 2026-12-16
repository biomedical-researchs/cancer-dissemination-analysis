"""CSV table and 3-panel visual QA overlay exporter.

Why this exporter exists:
    Numbers in a spreadsheet are only trustworthy when a biologist can visually
    verify what was segmented on each fish. For every sample, this exporter:
        1. Updates `angiogenesis_metrics.csv` in `output_dir` with all 4 core
           metrics and ROI sizes.
        2. Saves a 3-panel QA PNG (`<fish_id>_qa_overlay.png`) showing:
           - Panel 1: Raw Brightfield + Body/Yolk + Expanded ROI outline
           - Panel 2: Expanded ROI + Vessels + Skeleton + Branches + Sprout Tips
           - Panel 3: Tumor-Vessel Contact Overlay (or Healthy Control notice)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.modules.angiogenesis.application.dtos import (
    AnalysisExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.angiogenesis.application.interfaces.result_exporter import (
    ResultExporterInterface,
)


class CsvOverlayExporter(ResultExporterInterface):
    """Write metrics CSV rows and 3-panel visual QA PNG figures."""

    CSV_COLUMNS: tuple[str, ...] = (
        "fish_id",
        "has_tumor_channel",
        "image_height",
        "image_width",
        "whole_fish_area_px",
        "body_area_px",
        "yolk_area_px",
        "roi_area_px",
        "roi_dilation_radius_px",
        "vessel_roi_area_px",
        "tumor_roi_area_px",
        "vessel_density",
        "total_vessel_length_px",
        "total_vessel_length_um",
        "branch_point_count",
        "sprout_endpoint_count",
        "tumor_directed_sprout_count",
        "tumor_vessel_contact_ratio",
        "warnings",
    )

    def __init__(
        self,
        default_output_dir: Path | str | None = None,
        csv_filename: str = "angiogenesis_metrics.csv",
    ) -> None:
        self._default_output_dir = (
            Path(default_output_dir) if default_output_dir is not None else None
        )
        self._csv_filename = csv_filename

    @staticmethod
    def _normalize_display(channel: np.ndarray) -> np.ndarray:
        """Stretch a 2D grayscale channel gently to `[0, 1]` for clear visualization."""
        arr = np.asarray(channel, dtype=np.float32)
        p1, p995 = np.percentile(arr, [1.0, 99.5])
        if p995 <= p1:
            hi = float(arr.max())
            return (arr / hi) if hi > 0 else np.zeros_like(arr, dtype=np.float32)
        return np.clip((arr - float(p1)) / float(p995 - p1), 0.0, 1.0)

    @staticmethod
    def _compute_crop_bounds(
        mask: np.ndarray,
        pad_px: int = 35,
    ) -> tuple[int, int, int, int]:
        """Compute `(r0, r1, c0, c1)` bounding box around `mask` with padding."""
        h, w = mask.shape
        if not np.any(mask):
            return 0, h, 0, w
        rows, cols = np.where(mask)
        r0 = max(0, int(rows.min()) - pad_px)
        r1 = min(h, int(rows.max()) + pad_px + 1)
        c0 = max(0, int(cols.min()) - pad_px)
        c1 = min(w, int(cols.max()) + pad_px + 1)
        return r0, r1, c0, c1

    def _upsert_csv_row(
        self,
        csv_path: Path,
        row: dict[str, str],
    ) -> None:
        """Insert or update a row keyed by `fish_id` in `angiogenesis_metrics.csv`."""
        existing_rows: list[dict[str, str]] = []
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for item in reader:
                    existing_rows.append(dict(item))

        updated = False
        for idx, existing in enumerate(existing_rows):
            if existing.get("fish_id") == row["fish_id"]:
                existing_rows[idx] = row
                updated = True
                break
        if not updated:
            existing_rows.append(row)

        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.CSV_COLUMNS))
            writer.writeheader()
            for item in existing_rows:
                writer.writerow({col: item.get(col, "") for col in self.CSV_COLUMNS})

    def _build_csv_row(self, bundle: AnalysisExportBundleDTO) -> dict[str, str]:
        """Format bundle measurements into clean CSV string fields."""
        h, w = bundle.fish_image.shape
        m = bundle.metrics
        return {
            "fish_id": bundle.request.fish_id,
            "has_tumor_channel": str(bundle.fish_image.has_tumor),
            "image_height": str(h),
            "image_width": str(w),
            "whole_fish_area_px": str(bundle.anatomy.whole_fish_area_px),
            "body_area_px": str(bundle.anatomy.body_area_px),
            "yolk_area_px": str(bundle.anatomy.yolk_area_px),
            "roi_area_px": str(bundle.roi.area_px),
            "roi_dilation_radius_px": str(bundle.roi.dilation_radius_px),
            "vessel_roi_area_px": str(bundle.vessels.roi_area_px),
            "tumor_roi_area_px": (
                str(bundle.tumor.roi_area_px) if bundle.tumor is not None else ""
            ),
            "vessel_density": f"{m.vessel_density:.6f}",
            "total_vessel_length_px": f"{m.total_vessel_length_px:.2f}",
            "total_vessel_length_um": (
                f"{m.total_vessel_length_um:.2f}"
                if m.total_vessel_length_um is not None
                else ""
            ),
            "branch_point_count": str(m.branch_point_count),
            "sprout_endpoint_count": str(m.sprout_endpoint_count),
            "tumor_directed_sprout_count": (
                str(m.tumor_directed_sprout_count)
                if m.tumor_directed_sprout_count is not None
                else ""
            ),
            "tumor_vessel_contact_ratio": (
                f"{m.tumor_vessel_contact_ratio:.6f}"
                if m.tumor_vessel_contact_ratio is not None
                else ""
            ),
            "warnings": " | ".join(bundle.warnings),
        }

    def _render_overlay_png(
        self,
        bundle: AnalysisExportBundleDTO,
        png_path: Path,
    ) -> None:
        """Render the 3-panel QA figure for visual verification."""
        bf_norm = self._normalize_display(bundle.fish_image.brightfield)
        vasc_norm = self._normalize_display(bundle.fish_image.vasculature)
        roi_mask = bundle.roi.mask
        r0, r1, c0, c1 = self._compute_crop_bounds(
            roi_mask if np.any(roi_mask) else bundle.anatomy.whole_fish_mask,
            pad_px=40,
        )

        fig, axes = plt.subplots(1, 3, figsize=(19, 6), dpi=160)
        fig.patch.set_facecolor("#101418")

        # --- Panel 1: Raw BF + Body/Yolk + Expanded ROI ---
        ax0 = axes[0]
        ax0.imshow(bf_norm, cmap="gray", vmin=0.0, vmax=1.0)
        if np.any(bundle.anatomy.body_mask):
            ax0.contour(
                bundle.anatomy.body_mask.astype(np.float32),
                levels=[0.5],
                colors=["#00e5ff"],
                linewidths=1.2,
            )
        if np.any(bundle.anatomy.yolk_mask):
            ax0.contour(
                bundle.anatomy.yolk_mask.astype(np.float32),
                levels=[0.5],
                colors=["#ffd54f"],
                linewidths=1.6,
            )
        if np.any(roi_mask):
            ax0.contour(
                roi_mask.astype(np.float32),
                levels=[0.5],
                colors=["#76ff03"],
                linewidths=1.3,
                linestyles="--",
            )
        ax0.set_title(
            f"{bundle.request.fish_id} — Raw BF + Body (cyan) / Yolk (gold) / ROI (+{bundle.roi.dilation_radius_px}px)",
            color="white",
            fontsize=10,
        )
        ax0.axis("off")

        # --- Panel 2: Expanded ROI + Vessels + Skeleton / Branches / Tips ---
        ax1 = axes[1]
        vasc_crop = vasc_norm[r0:r1, c0:c1]
        roi_crop = roi_mask[r0:r1, c0:c1]
        vessel_crop = bundle.vessels.roi_vessel_mask[r0:r1, c0:c1]
        skel_crop = bundle.topology.skeleton_mask[r0:r1, c0:c1]

        panel2_rgb = np.zeros((r1 - r0, c1 - c0, 3), dtype=np.float32)
        panel2_rgb[:, :, 0] = 0.20 * vasc_crop
        panel2_rgb[:, :, 1] = 0.55 * vasc_crop
        panel2_rgb[:, :, 2] = 0.25 * vasc_crop
        panel2_rgb[vessel_crop] = np.array([0.10, 0.78, 0.32], dtype=np.float32)
        panel2_rgb[skel_crop] = np.array([0.96, 0.98, 0.96], dtype=np.float32)

        ax1.imshow(panel2_rgb)
        if np.any(roi_crop):
            ax1.contour(
                roi_crop.astype(np.float32),
                levels=[0.5],
                colors=["#76ff03"],
                linewidths=1.3,
                linestyles="--",
            )

        bp_coords = bundle.topology.branch_point_coords
        if bp_coords.shape[0] > 0:
            ax1.scatter(
                bp_coords[:, 1] - c0,
                bp_coords[:, 0] - r0,
                s=22,
                c="#ffb300",
                marker="o",
                edgecolors="black",
                linewidths=0.4,
                label=f"Branches ({bundle.metrics.branch_point_count})",
                zorder=4,
            )

        ep_coords = bundle.topology.sprout_endpoint_coords
        if ep_coords.shape[0] > 0:
            ax1.scatter(
                ep_coords[:, 1] - c0,
                ep_coords[:, 0] - r0,
                s=28,
                c="#00e5ff",
                marker="^",
                edgecolors="black",
                linewidths=0.4,
                label=f"Sprout tips ({bundle.metrics.sprout_endpoint_count})",
                zorder=5,
            )

        tep_coords = bundle.topology.tumor_directed_endpoint_coords
        if tep_coords.shape[0] > 0:
            ax1.scatter(
                tep_coords[:, 1] - c0,
                tep_coords[:, 0] - r0,
                s=52,
                c="#ff1744",
                marker="*",
                edgecolors="white",
                linewidths=0.4,
                label=f"Tumor-directed ({bundle.metrics.tumor_directed_sprout_count})",
                zorder=6,
            )

        m = bundle.metrics
        ax1.set_title(
            f"ROI Vessels & Topology | Density={m.vessel_density:.3f}, "
            f"Len={m.total_vessel_length_px:.0f}px",
            color="white",
            fontsize=10,
        )
        if bp_coords.shape[0] > 0 or ep_coords.shape[0] > 0:
            leg = ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.75)
            leg.get_frame().set_facecolor("#1c2228")
            for txt in leg.get_texts():
                txt.set_color("white")
        ax1.axis("off")

        # --- Panel 3: Tumor-Vessel Contact Overlay ---
        ax2 = axes[2]
        panel3_rgb = np.zeros((r1 - r0, c1 - c0, 3), dtype=np.float32)
        panel3_rgb[:, :, 1] = np.clip(
            0.35 * vasc_crop + 0.65 * vessel_crop.astype(np.float32),
            0.0,
            1.0,
        )

        if bundle.fish_image.tumor is not None and bundle.tumor is not None:
            tum_norm = self._normalize_display(bundle.fish_image.tumor)[r0:r1, c0:c1]
            tum_crop = bundle.tumor.roi_tumor_mask[r0:r1, c0:c1]
            panel3_rgb[:, :, 0] = np.clip(
                0.35 * tum_norm + 0.75 * tum_crop.astype(np.float32),
                0.0,
                1.0,
            )
            if bundle.tumor_contact.overlap_mask is not None:
                ov_crop = bundle.tumor_contact.overlap_mask[r0:r1, c0:c1]
                # Highlight ROI tumor pixels in vessel contact in bright yellow.
                panel3_rgb[ov_crop] = np.array([1.0, 0.95, 0.15], dtype=np.float32)

            ax2.imshow(panel3_rgb)
            if np.any(roi_crop):
                ax2.contour(
                    roi_crop.astype(np.float32),
                    levels=[0.5],
                    colors=["#76ff03"],
                    linewidths=1.2,
                    linestyles="--",
                )
            if np.any(tum_crop):
                ax2.contour(
                    tum_crop.astype(np.float32),
                    levels=[0.5],
                    colors=["#ff5252"],
                    linewidths=1.2,
                )

            contact_str = (
                f"{m.tumor_vessel_contact_ratio:.3f}"
                if m.tumor_vessel_contact_ratio is not None
                else "None (0 px tumor in ROI)"
            )
            ax2.set_title(
                f"Tumor (red) + Vessels (green) + Contact (yellow) | Ratio={contact_str}",
                color="white",
                fontsize=10,
            )
        else:
            ax2.imshow(panel3_rgb)
            if np.any(roi_crop):
                ax2.contour(
                    roi_crop.astype(np.float32),
                    levels=[0.5],
                    colors=["#76ff03"],
                    linewidths=1.2,
                    linestyles="--",
                )
            ax2.text(
                0.5,
                0.5,
                "Healthy Control Mode\n(No Tumor Channel)\ntumor_vessel_contact_ratio = None",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                color="white",
                fontsize=11,
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "#1c2228", "alpha": 0.85},
            )
            ax2.set_title(
                "Tumor–Vessel Contact | Healthy Control (None)",
                color="white",
                fontsize=10,
            )
        ax2.axis("off")

        plt.tight_layout()
        fig.savefig(str(png_path), facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)

    def export(self, bundle: AnalysisExportBundleDTO) -> ExportArtifactsDTO:
        """Write CSV row and 3-panel QA PNG when an `output_dir` is configured."""
        out_dir_raw = bundle.request.output_dir or self._default_output_dir
        if out_dir_raw is None:
            return ExportArtifactsDTO(csv_path=None, overlay_png_path=None)

        out_dir = Path(out_dir_raw)
        out_dir.mkdir(parents=True, exist_ok=True)

        csv_path = out_dir / self._csv_filename
        row = self._build_csv_row(bundle)
        self._upsert_csv_row(csv_path, row)

        safe_id = "".join(
            ch if (ch.isalnum() or ch in {"-", "_"}) else "_"
            for ch in bundle.request.fish_id
        )
        png_path = out_dir / f"{safe_id}_qa_overlay.png"
        self._render_overlay_png(bundle, png_path)

        return ExportArtifactsDTO(
            csv_path=csv_path,
            overlay_png_path=png_path,
        )
