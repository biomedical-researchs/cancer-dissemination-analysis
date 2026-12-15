"""Tiny pure-Python stand-ins for NumPy arrays, so contract tests run in CI without NumPy."""

from __future__ import annotations

from typing import Callable, List, Sequence


class Grid:
    """A 2-D array supporting ``shape``, ``dtype``, element-wise ``==`` / ``>`` and ``all()``."""

    def __init__(self, rows: Sequence[Sequence], dtype: str = "uint8") -> None:
        self.rows: List[list] = [list(r) for r in rows]
        self.dtype = dtype

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def _map(self, other, op: Callable) -> "Grid":
        if isinstance(other, Grid):
            return Grid([[op(a, b) for a, b in zip(ra, rb)] for ra, rb in zip(self.rows, other.rows)], "bool")
        return Grid([[op(a, other) for a in r] for r in self.rows], "bool")

    def __eq__(self, other):  # noqa: D105 - element-wise, like NumPy
        return self._map(other, lambda a, b: a == b)

    def __gt__(self, other):
        return self._map(other, lambda a, b: a > b)

    def all(self) -> bool:
        return all(all(r) for r in self.rows)

    __hash__ = None


class Shaped:
    """Only ``shape`` and ``dtype`` (for input-validation tests)."""

    def __init__(self, shape, dtype: str = "uint8") -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
