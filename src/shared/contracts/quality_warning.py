"""A quality-control flag attached to a segmentation result (the masks are never changed)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.shared.exceptions import ContractViolationError


@dataclass(frozen=True)
class QualityWarning:
    """One QC finding.

    severity:
        info      worth knowing, usually harmless
        warning   inspect the masks before using them quantitatively
        critical  the masks are unusable for this image (e.g. no larva found)
    """

    SEVERITIES = ("info", "warning", "critical")

    code: str
    severity: str
    message: str
    value: Optional[float] = None

    def __post_init__(self) -> None:
        if self.severity not in self.SEVERITIES:
            raise ContractViolationError(f"severity must be one of {self.SEVERITIES}, got {self.severity!r}")
        if not self.code:
            raise ContractViolationError("code is required")
