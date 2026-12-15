"""Infrastructure adapters and concrete services for the body / yolk-sac segmentation module.

Architectural rules:
    - One Class per File: Place each concrete service class in its own dedicated
      `.py` file to enable conflict-free parallel development.
    - Implements this module's own `application/interfaces/`.
    - Must never be imported by `src/presentation/` or by sibling modules under
      `src/modules/`.

Third-party dependencies (PyTorch, MONAI, NumPy, Pillow) are imported by the
individual files below, never by this `__init__`, so the package skeleton stays
importable in the lightweight CI environment. Tested with MONAI 1.5.2 / 1.6.x
and PyTorch >= 2.4; see `requirements-model1.txt`.
"""
