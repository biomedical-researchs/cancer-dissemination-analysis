"""Dissemination feature module (independent vertical slice).

Architectural rules:
    - Strict Module Isolation: Must NEVER import from any sibling module under
      `src/modules/`. Any cross-module primitives must live in `src/shared/`.
    - Clean Architecture: Keep strict inward dependencies across `domain/`,
      `application/`, and `infrastructure/`.
    - Standalone Execution: Run independently via `python -m src.modules.dissemination`.
"""
