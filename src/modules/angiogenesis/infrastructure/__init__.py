"""Infrastructure adapters for the angiogenesis module.

Rules:
    - One concrete class per file.
    - Implements this module's own `application/interfaces/`.
    - Shared adapters (TIFF loader, Model 1 segmenter, tumor segmenter) live in
      `src/shared/infrastructure/`.
    - Never imported by any presentation layer or by sibling modules.
"""
