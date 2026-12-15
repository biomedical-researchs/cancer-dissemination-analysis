"""Result of the leakage / integrity verification of a split."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class SplitIntegrityReport:
    """Counts per split and every violated invariant (empty list = clean)."""

    samples_per_split: Dict[str, int]
    checked_invariants: List[str]
    violations: List[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not self.violations
