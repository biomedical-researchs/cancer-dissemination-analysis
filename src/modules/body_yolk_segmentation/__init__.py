"""Body / yolk-sac segmentation feature module (Model 1, independent vertical slice).

Segments a single zebrafish larva in a grayscale brightfield image into
0 = background, 1 = body excluding the yolk sac, 2 = yolk sac, and derives the
whole-body mask (``label > 0``, yolk included) and the yolk mask (``label == 2``)
at the original image resolution.

Architectural rules:
    - Strict Module Isolation: Must NEVER import from any sibling module under
      `src/modules/`. Any cross-module primitives must live in `src/shared/`.
    - Clean Architecture: Keep strict inward dependencies across `domain/`,
      `application/`, and `infrastructure/`. PyTorch / MONAI / NumPy / Pillow are
      used only inside `infrastructure/` and are imported only when an
      infrastructure file is imported (never by the package `__init__` files).
    - Standalone Execution: Run independently via
      `python -m src.modules.body_yolk_segmentation`.
"""
