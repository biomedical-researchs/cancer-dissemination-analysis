"""Shared abstract contracts for loading images and segmenting specimens.

Rule: files here import only `src.shared.domain`, `src.shared.dtos`, the Python
standard library, and NumPy type hints inside `TYPE_CHECKING`.
Concrete classes live in `src/shared/infrastructure/`.
"""
