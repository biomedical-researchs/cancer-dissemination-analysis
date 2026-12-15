"""Audit record of how one near-duplicate pair was handled before training."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PairResolution:
    """Outcome for one pair.

    ``action`` is one of:
        ``same_split``          both samples already share a split: no change
        ``not_duplicate``       a human decided the pair is not a duplicate: no change
        ``not_in_dataset``      at least one sample is not in the prepared splits
        ``exclude``             the pair crosses splits: ``excluded_stem`` is removed
    """

    a: str
    b: str
    split_a: str
    split_b: str
    effective_verdict: str
    action: str
    excluded_stem: str = ""
    excluded_from_split: str = ""
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
