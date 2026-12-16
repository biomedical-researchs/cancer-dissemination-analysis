"""Domain layer for the angiogenesis module.

Dependency rule:
    Only the Python standard library, NumPy, SciPy (for pure array math),
    `src.shared.domain`, and `src.shared.exceptions`. Never imports
    `application/`, `infrastructure/`, any presentation layer, or a sibling
    module under `src/modules/`. No file I/O.
"""
