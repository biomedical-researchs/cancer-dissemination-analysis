# Vendored `vessel_metrics` (`mcgarrysd/vessel_metrics`)

This folder packages the open-source 2D vascular analysis module by S.D. McGarry
(University of Calgary, `https://github.com/mcgarrysd/vessel_metrics`,
`final_scripts/vessel_metrics.py`) as an installable local Python package so it
runs cleanly on Python 3.11+ with modern `numpy` (2.x) and `scikit-image` (0.26+).

## Why this local package exists

The upstream GitHub repository does not include a `setup.py` or `pyproject.toml`
and imports legacy Python 3.8 GUI/CZI libraries (`aicsimageio`, `easygui`,
`icecream`) at module import time.

We keep the real upstream functions and signatures (`segment_image`,
`preprocess_seg`, `skeletonize_vm`, `find_branchpoints`, `find_endpoints`,
`network_length`, `vessel_length`, `vessel_density_roi`, `branchpoint_density_roi`,
`whole_anatomy_diameter`, etc.) while applying small compatibility fixes:

1. **Optional GUI/CZI imports:** `aicsimageio`, `easygui`, and `icecream` are
   imported inside `try/except ImportError` blocks so headless 2D analysis works
   without legacy GUI packages.
2. **`scikit-image` 0.26 import path:** Imports `hessian_matrix_eigvals` from
   `skimage.feature` (falling back to `skimage.filters.ridges` on older versions).
3. **NumPy 2.x scalar conversion:** Extracts 0D scalars safely from `cv2.fitLine`
   outputs and guards `cv2.fitLine` when a segment has fewer than 2 endpoints.
4. **Border-safe 3x3 slicing & background skip in `fix_skel_artefacts`:**
   Fixes `np.unique(bp_labels)[1:]` so background label `0` is skipped during
   skeleton artifact cleanup, clamps `0`-border indices in 3x3 neighborhood
   windows, and exposes `seg_thresh` on `skeletonize_vm(label, seg_thresh=20)`.

## Local Installation

```bash
pip install -e vendor/vessel_metrics
```
