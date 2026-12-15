"""Result of checking that a base checkpoint may be fine-tuned on the current data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class CompatibilityReport:
    """Every check that was run and every violated one (empty ``violations`` = compatible)."""

    checked: List[str]
    violations: List[str] = field(default_factory=list)

    @property
    def is_compatible(self) -> bool:
        return not self.violations
