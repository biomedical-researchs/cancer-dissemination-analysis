"""Adapter wrapping `mcgarrysd/vessel_metrics` behind `VesselMetricEngineInterface`.

Why this adapter exists:
    Our Domain and Application layers never depend directly on external research
    libraries. This adapter translates our boolean ROI masks into calls to
    `vessel_metrics` (`vessel_density_roi`, `skeletonize_vm`, `network_length`,
    `branchpoint_density_roi`, and `find_endpoints`), then applies ROI border
    exclusion and tumor-directed sprout distance and angle checks before
    returning a pure `VesselTopologyResult`.
"""

from __future__ import annotations

import math

import numpy as np
import vessel_metrics as vm
from scipy import ndimage
from skimage.morphology import skeletonize

from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO
from src.modules.angiogenesis.application.interfaces.vessel_metric_engine import (
    VesselMetricEngineInterface,
)
from src.modules.angiogenesis.domain.models import VesselTopologyResult
from src.shared.domain.models import TumorMask


class VesselMetricsAdapter(VesselMetricEngineInterface):
    """Compute Metrics 1, 2, and 3 using `mcgarrysd/vessel_metrics`."""

    SPROUT_TRACE_STEPS: int = 6

    def __init__(self, skeleton_prune_px: int = 5) -> None:
        if skeleton_prune_px < 1:
            raise ValueError("skeleton_prune_px must be >= 1.")
        self._skeleton_prune_px = int(skeleton_prune_px)

    @staticmethod
    def _build_interior_roi_mask(
        roi_mask: np.ndarray, border_exclusion_px: int
    ) -> np.ndarray:
        """Return ROI pixels strictly more than `border_exclusion_px` inside the ROI border.

        Why we exclude the ROI border:
            Large pre-existing vessels (like the dorsal aorta or cardinal vein)
            often enter and exit across the ROI boundary. Cutting them at the
            ROI edge creates fake endpoints right on the border. Excluding tips
            within `border_exclusion_px` of the ROI boundary ensures we only
            count true internal sprout tips.
        """
        if border_exclusion_px <= 0 or not np.any(roi_mask):
            return roi_mask.astype(bool, copy=True)

        # Pad by 1 pixel of False so the outer image frame is also treated as a border.
        padded = np.pad(
            roi_mask.astype(bool),
            pad_width=1,
            mode="constant",
            constant_values=False,
        )
        dist_inside = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        return (dist_inside > float(border_exclusion_px)).astype(bool)

    @staticmethod
    def _extract_branch_centroids(bp_u8: np.ndarray) -> np.ndarray:
        """Compute `(row, col)` centroids for each 8-connected junction in `bp_u8`."""
        if not np.any(bp_u8):
            return np.empty((0, 2), dtype=np.float32)

        structure = np.ones((3, 3), dtype=np.int32)
        labeled, count = ndimage.label(bp_u8 > 0, structure=structure)
        if count == 0:
            return np.empty((0, 2), dtype=np.float32)

        centers = ndimage.center_of_mass(
            bp_u8 > 0,
            labeled,
            index=list(range(1, count + 1)),
        )
        return np.asarray(centers, dtype=np.float32).reshape(-1, 2)

    @classmethod
    def _trace_tip_anchor(
        cls,
        tip_rc: tuple[int, int],
        skel_bool: np.ndarray,
        bp_bool: np.ndarray,
    ) -> tuple[int, int]:
        """Walk a few pixels backward along the skeleton from a sprout tip.

        The vector from the returned anchor pixel to `tip_rc` points in the
        outward growth direction of the sprout.
        """
        h, w = skel_bool.shape
        cy, cx = tip_rc
        visited: set[tuple[int, int]] = {(cy, cx)}

        for step in range(cls.SPROUT_TRACE_STEPS):
            y0, y1 = max(0, cy - 1), min(h, cy + 2)
            x0, x1 = max(0, cx - 1), min(w, cx + 2)
            candidates: list[tuple[int, int]] = []
            for ny in range(y0, y1):
                for nx in range(x0, x1):
                    if (ny, nx) not in visited and skel_bool[ny, nx]:
                        candidates.append((ny, nx))

            if not candidates:
                break

            # Prefer non-junction pixels when stepping away from the tip; stop once
            # we reach a branch point so we do not turn down a parent vessel.
            non_bp = [pt for pt in candidates if not bp_bool[pt[0], pt[1]]]
            next_pt = non_bp[0] if non_bp else candidates[0]
            visited.add(next_pt)
            cy, cx = next_pt
            if bp_bool[cy, cx] and step >= 1:
                break

        return cy, cx

    @classmethod
    def _find_tumor_directed_endpoints(
        cls,
        sprout_coords: np.ndarray,
        skel_bool: np.ndarray,
        bp_bool: np.ndarray,
        tumor_mask: TumorMask,
        max_angle_deg: float,
        max_distance_px: float,
    ) -> np.ndarray:
        """Keep sprout tips near the tumor whose growth direction points toward it."""
        if sprout_coords.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)

        # Prefer tumor inside the ROI; fall back to whole-fish tumor if the mass
        # sits right outside the ROI boundary and attracts vessels toward it.
        target_tumor = (
            tumor_mask.roi_tumor_mask
            if np.any(tumor_mask.roi_tumor_mask)
            else tumor_mask.whole_fish_tumor_mask
        )
        if not np.any(target_tumor):
            return np.empty((0, 2), dtype=np.float32)

        dist_to_tumor, nearest_indices = ndimage.distance_transform_edt(
            ~target_tumor,
            return_indices=True,
        )
        tumor_pts = np.argwhere(target_tumor)
        tumor_centroid_y = float(np.mean(tumor_pts[:, 0]))
        tumor_centroid_x = float(np.mean(tumor_pts[:, 1]))

        directed: list[tuple[float, float]] = []
        for row_f, col_f in sprout_coords:
            ey, ex = int(round(float(row_f))), int(round(float(col_f)))
            if float(dist_to_tumor[ey, ex]) > float(max_distance_px):
                continue

            ay, ax = cls._trace_tip_anchor((ey, ex), skel_bool, bp_bool)

            tip_vy = float(ey - ay)
            tip_vx = float(ex - ax)
            tip_norm = math.hypot(tip_vy, tip_vx)
            if tip_norm <= 1e-6:
                continue

            if target_tumor[ey, ex]:
                # Tip has already entered the tumor mass. If it grew in from outside
                # or points toward the tumor center, count it as tumor-directed.
                if not target_tumor[ay, ax]:
                    directed.append((float(ey), float(ex)))
                    continue
                to_tum_y = tumor_centroid_y - float(ay)
                to_tum_x = tumor_centroid_x - float(ax)
            else:
                nearest_y = float(nearest_indices[0, ey, ex])
                nearest_x = float(nearest_indices[1, ey, ex])
                to_tum_y = nearest_y - float(ey)
                to_tum_x = nearest_x - float(ex)

            tum_norm = math.hypot(to_tum_y, to_tum_x)
            if tum_norm <= 1e-6:
                directed.append((float(ey), float(ex)))
                continue

            cos_angle = (tip_vy * to_tum_y + tip_vx * to_tum_x) / (tip_norm * tum_norm)
            cos_angle = max(-1.0, min(1.0, cos_angle))
            angle_deg = math.degrees(math.acos(cos_angle))
            if angle_deg <= float(max_angle_deg):
                directed.append((float(ey), float(ex)))

        if not directed:
            return np.empty((0, 2), dtype=np.float32)
        return np.asarray(directed, dtype=np.float32)

    def compute_metrics(
        self,
        vessel_roi_mask: np.ndarray,
        roi_mask: np.ndarray,
        tumor_mask: TumorMask | None,
        config: AnalysisConfigDTO,
    ) -> VesselTopologyResult:
        """Compute vessel density, total skeleton length, branches, and sprout tips."""
        roi_bool = np.asarray(roi_mask, dtype=bool)
        vessels_bool = np.logical_and(np.asarray(vessel_roi_mask, dtype=bool), roi_bool)

        roi_area = int(np.count_nonzero(roi_bool))
        empty_coords = np.empty((0, 2), dtype=np.float32)

        if roi_area == 0 or not np.any(vessels_bool):
            empty_skel = np.zeros_like(roi_bool, dtype=bool)
            zero_um = 0.0 if config.pixel_size_um is not None else None
            zero_directed = 0 if tumor_mask is not None else None
            return VesselTopologyResult(
                vessel_density=0.0,
                total_vessel_length_px=0.0,
                total_vessel_length_um=zero_um,
                branch_point_count=0,
                sprout_endpoint_count=0,
                tumor_directed_sprout_count=zero_directed,
                skeleton_mask=empty_skel,
                branch_point_coords=empty_coords,
                sprout_endpoint_coords=empty_coords,
                tumor_directed_endpoint_coords=empty_coords,
            )

        vessel_u8 = vessels_bool.astype(np.uint8)

        # Metric 1: Vessel density via `vessel_metrics.vessel_density_roi`,
        # rescaled from the full rectangular canvas to the exact ROI mask area.
        canvas_density = float(vm.vessel_density_roi(vessel_u8, vessel_u8))
        canvas_area = float(vessel_u8.shape[0] * vessel_u8.shape[1])
        vessel_density = float(
            np.clip((canvas_density * canvas_area) / float(roi_area), 0.0, 1.0)
        )

        # Skeleton & branching via `vessel_metrics.skeletonize_vm`.
        prune_thresh = max(1, self._skeleton_prune_px)
        skel_vm, edges_vm, bp_vm = vm.skeletonize_vm(vessel_u8, seg_thresh=prune_thresh)

        skel_bool = np.logical_and(skel_vm > 0, roi_bool)
        edges_u8 = np.logical_and(edges_vm > 0, roi_bool).astype(np.uint8)
        bp_u8 = np.logical_and(bp_vm > 0, roi_bool).astype(np.uint8)

        # Fallback if a very small vessel mask (<10 px) was pruned empty by `fix_skel_artefacts`.
        if not np.any(skel_bool):
            skel_bool = np.logical_and(skeletonize(vessel_u8 > 0), roi_bool)
            edges_raw, bp_raw = vm.find_branchpoints(skel_bool.astype(np.uint8))
            edges_u8 = np.logical_and(edges_raw > 0, roi_bool).astype(np.uint8)
            bp_u8 = np.logical_and(bp_raw > 0, roi_bool).astype(np.uint8)

        skel_u8 = skel_bool.astype(np.uint8)

        # Metric 2: Total skeleton length via `vessel_metrics.network_length`.
        total_length_px = float(vm.network_length(skel_u8))
        total_length_um = (
            total_length_px * float(config.pixel_size_um)
            if config.pixel_size_um is not None
            else None
        )

        # Metric 3a: Branch point count via `vessel_metrics.branchpoint_density_roi`.
        num_branchpoints, _ = vm.branchpoint_density_roi(skel_u8, edges_u8, bp_u8)
        branch_point_count = int(num_branchpoints)
        branch_coords = self._extract_branch_centroids(bp_u8)

        # Metric 3b: Free sprout endpoints via `vessel_metrics.find_endpoints`,
        # excluding cut vessel ends within `border_exclusion_px` of the ROI boundary.
        raw_ep_coords, _ = vm.find_endpoints(skel_u8)
        interior_roi = self._build_interior_roi_mask(
            roi_bool,
            border_exclusion_px=config.border_exclusion_px,
        )
        valid_eps: list[tuple[float, float]] = []
        for r_idx, c_idx in raw_ep_coords:
            ri, ci = int(r_idx), int(c_idx)
            if interior_roi[ri, ci]:
                valid_eps.append((float(ri), float(ci)))

        sprout_coords = (
            np.asarray(valid_eps, dtype=np.float32) if valid_eps else empty_coords
        )
        sprout_count = int(sprout_coords.shape[0])

        # Metric 3c: Tumor-directed sprout count (None when no tumor channel exists).
        if tumor_mask is None:
            tumor_directed_count: int | None = None
            tumor_directed_coords = empty_coords
        else:
            tumor_directed_coords = self._find_tumor_directed_endpoints(
                sprout_coords=sprout_coords,
                skel_bool=skel_bool,
                bp_bool=bp_u8 > 0,
                tumor_mask=tumor_mask,
                max_angle_deg=config.tumor_direction_angle_deg,
                max_distance_px=config.max_tumor_sprout_distance_px,
            )
            tumor_directed_count = int(tumor_directed_coords.shape[0])

        return VesselTopologyResult(
            vessel_density=vessel_density,
            total_vessel_length_px=total_length_px,
            total_vessel_length_um=total_length_um,
            branch_point_count=branch_point_count,
            sprout_endpoint_count=sprout_count,
            tumor_directed_sprout_count=tumor_directed_count,
            skeleton_mask=skel_bool,
            branch_point_coords=branch_coords,
            sprout_endpoint_coords=sprout_coords,
            tumor_directed_endpoint_coords=tumor_directed_coords,
        )
