"""Shared contracts between feature modules (one class / interface per file).

Modules never import each other. A producer module implements a port defined
here, a consumer module depends only on that port, and the composition root
(`main.py`) wires the two together.

Dependency rule:
    Pure Python standard library + `src.shared.exceptions` only. Array fields are
    typed as ``Any`` (NumPy arrays at runtime) so no third-party import is needed.
"""
