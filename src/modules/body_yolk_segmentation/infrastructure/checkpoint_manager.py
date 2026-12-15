"""Atomic best / latest checkpoints in a run directory (survives Colab disconnects)."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


class CheckpointManager:
    """Writes ``best.pt`` (inference weights + metadata) and ``latest.pt`` (full resume state).

    Files are written to ``<name>.tmp`` and then atomically renamed, so an
    interrupted write never leaves a truncated checkpoint behind.

    ``best.pt`` contains only tensors and plain Python values and is loaded with
    ``weights_only=True``. ``latest.pt`` also holds NumPy RNG state and is loaded
    with ``weights_only=False``: only load ``latest.pt`` files this pipeline wrote.
    """

    BEST, LATEST = "best.pt", "latest.pt"

    def __init__(self, run_dir: str) -> None:
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)

    def path(self, name: str) -> str:
        return os.path.join(self.run_dir, name)

    def _atomic_save(self, obj: dict, name: str) -> str:
        final = self.path(name)
        tmp = final + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, final)
        return final

    def save_best(self, state: dict) -> str:
        return self._atomic_save(state, self.BEST)

    def save_latest(self, state: dict) -> str:
        return self._atomic_save(state, self.LATEST)

    def load_latest(self, map_location: str = "cpu") -> Optional[dict]:
        p = self.path(self.LATEST)
        return torch.load(p, map_location=map_location, weights_only=False) if os.path.isfile(p) else None

    def load_best(self, map_location: str = "cpu") -> Optional[dict]:
        p = self.path(self.BEST)
        return torch.load(p, map_location=map_location, weights_only=True) if os.path.isfile(p) else None

    @staticmethod
    def load_weights_file(path: str, map_location: str = "cpu") -> dict:
        """Load a ``best.pt`` from any (e.g. another run's) directory with ``weights_only=True``.

        Unlike the constructor, this never creates directories, so it is safe to point it at a
        protected run directory that must stay untouched.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return torch.load(path, map_location=map_location, weights_only=True)

    @staticmethod
    def capture_rng_state() -> dict:
        state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def restore_rng_state(state: dict) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
