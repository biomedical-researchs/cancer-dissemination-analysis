"""Shared cross-cutting primitives available to all feature modules.

Architectural rule:
    Code shared across modules under `src/modules/` must live here.
    Must remain lightweight, pure Python standard library where possible,
    and never import from `src/modules/` or `src/presentation/`.
"""
