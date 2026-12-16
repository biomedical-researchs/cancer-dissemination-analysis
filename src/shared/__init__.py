"""Shared building blocks used by every feature module.

Layout:
    - `domain/`: pure data models (stdlib + numpy only).
    - `interfaces/`: abstract contracts for loaders and segmenters.
    - `infrastructure/`: concrete loaders and segmenters (the only place with
      torch, monai, cv2, tifffile, scipy, or skimage).
    - `dtos.py`: plain input objects shared by modules.

Rule: code here never imports from `src/modules/` or any presentation layer.
"""
