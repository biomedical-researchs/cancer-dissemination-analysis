"""Infrastructure adapters and concrete services for the dissemination module.

Architectural rules:
    - One Class per File: Place each concrete service class in its own dedicated
      `.py` file to enable conflict-free parallel development.
    - Implements this module's own `application/interfaces/`.
    - Must never be imported by `src/presentation/` or by sibling modules under
      `src/modules/`.
"""
