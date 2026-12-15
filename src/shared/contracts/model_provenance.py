"""Identity of the trained model that produced a result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from src.shared.exceptions import ContractViolationError


@dataclass(frozen=True)
class ModelProvenance:
    """Which model, which exact checkpoint file, on which device.

    ``checkpoint_sha256`` identifies the weights byte for byte; ``details`` holds
    further plain-text facts (epoch, source revision, validation status ...).
    """

    model_name: str
    model_version: str
    checkpoint_sha256: str
    run_id: str
    device: str
    details: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sha = self.checkpoint_sha256
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ContractViolationError(f"checkpoint_sha256 must be 64 lowercase hex characters, got {sha!r}")
        if not self.model_name or not self.model_version:
            raise ContractViolationError("model_name and model_version are required")
