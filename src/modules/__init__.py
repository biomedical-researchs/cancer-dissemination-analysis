"""Independent vertical-slice feature modules (Modular Monolith).

Architectural rules:
    1. Strict Module Isolation: A module inside `src/modules/` must NEVER import
       from another module inside `src/modules/`. Shared code belongs in `src/shared/`.
    2. One Class / Interface per File: Inside each module, `entities/`, `dtos/`,
       `interfaces/`, `use_cases/`, and `infrastructure/` are packages where every
       class or abstract interface lives in its own dedicated `.py` file.
    3. Clean Architecture Inside Every Module:
       - `domain/`: Pure Python standard library + `src.shared.exceptions` only.
       - `application/`: Own `domain/`, `src.shared/`, and Python standard library only.
       - `infrastructure/`: Implements own `application/interfaces/`.
       - `__main__.py`: Standalone composition root without the web layer.
"""
