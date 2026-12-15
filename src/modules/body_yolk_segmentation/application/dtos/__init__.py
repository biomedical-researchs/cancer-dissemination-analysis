"""Data Transfer Objects (DTOs) for the body / yolk-sac segmentation module.

Architectural rules:
    - One Class per File: Place each DTO class in its own dedicated `.py` file
      to enable conflict-free parallel development.
    - Depends only on this module's own `domain/`, `src/shared/`, and the
      Python standard library.
"""
