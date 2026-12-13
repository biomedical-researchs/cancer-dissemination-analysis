"""Web presentation layer (updated incrementally as modules are integrated).

Architectural rule:
    Depends on completed module application interfaces/DTOs (or use cases wired
    through `main.py`) and `src/shared/`. Must NEVER import from any module's
    `infrastructure/` layer. `main.py` remains the single top-level composition
    root wiring completed modules into this layer.
"""
