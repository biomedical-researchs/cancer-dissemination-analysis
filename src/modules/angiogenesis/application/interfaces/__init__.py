"""Abstract service interfaces for the angiogenesis module.

Rules:
    - One interface (`ABC`) per file.
    - Import only this module's `domain/` and `application/dtos.py`,
      `src.shared.domain`, `src.shared.dtos`, and the Python standard library.
    - Concrete classes live in this module's `infrastructure/`.

The image loader, anatomy segmenter, and tumor segmenter interfaces are shared
by every module, so they live in `src/shared/interfaces/`.
"""
