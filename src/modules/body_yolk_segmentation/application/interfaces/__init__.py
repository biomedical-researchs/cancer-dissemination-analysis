"""Abstract service interfaces (ports) for the body / yolk-sac segmentation module.

Architectural rules:
    - One Interface per File: Place each abstract interface (`ABC`) in its own
      dedicated `.py` file to enable conflict-free parallel development.
    - Depends only on this module's own `domain/`, `application/dtos/`,
      `src/shared/`, and the Python standard library. Concrete implementations
      belong in this module's `infrastructure/`.
"""
