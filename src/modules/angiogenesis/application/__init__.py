"""Application layer for the angiogenesis module.

Dependency rule:
    Depends only on this module's own `domain/`, on `src.shared.domain`,
    `src.shared.dtos`, `src.shared.interfaces`, `src.shared.exceptions`, and
    the Python standard library. Never imports `infrastructure/`, any
    presentation layer, or a sibling module under `src/modules/`.
"""
