"""Conservative handling of unconfirmed near-duplicate pairs that cross splits."""

from __future__ import annotations

from typing import Dict, Iterable, List, Set

from src.modules.body_yolk_segmentation.application.dtos.near_duplicate_pair import NearDuplicatePair
from src.modules.body_yolk_segmentation.application.dtos.pair_resolution import PairResolution
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)

# A sample is removed from the split that is "closer to the final evaluation":
# a train/val pair loses its val member, a train/test or val/test pair its test member.
# Training data are never added or moved, and no sample changes split.
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


class ResolveCrossSplitPairsUseCase:
    """Decides, per pair, whether a split correction is needed.

    Pairs whose effective verdict is ``uncertain`` or ``duplicate`` are treated as
    potential duplicates (conservative default). A human ``not_duplicate``
    decision keeps both samples. When the two samples sit in different splits, the
    member in the later evaluation split is excluded, so that validation (model
    selection) and test (final internal estimate) cannot be inflated by a
    near-copy of a training image. The use case only returns decisions; writing a
    new, versioned split is the caller's job.
    """

    def __init__(self, verdicts_to_check: Iterable[str] = ("uncertain", "duplicate")) -> None:
        self._verdicts = set(verdicts_to_check)

    def execute(self, split_of: Dict[str, str], pairs: Iterable[NearDuplicatePair]) -> List[PairResolution]:
        out: List[PairResolution] = []
        for p in pairs:
            if p.verdict not in self._verdicts and not p.decision:
                continue  # automatic negative without a human decision: nothing to check
            verdict = p.effective_verdict
            sa, sb = split_of.get(p.a, ""), split_of.get(p.b, "")
            base = dict(a=p.a, b=p.b, split_a=sa, split_b=sb, effective_verdict=verdict)
            if not sa or not sb:
                out.append(PairResolution(**base, action="not_in_dataset",
                                          reason="at least one sample is not in the prepared splits"))
            elif verdict == "not_duplicate":  # only reachable through a human decision
                out.append(PairResolution(**base, action="not_duplicate", reason="human decision: not_duplicate"))
            elif sa == sb:
                out.append(PairResolution(**base, action="same_split", reason="both samples share a split"))
            else:
                for s in (sa, sb):
                    if s not in SPLIT_PRIORITY:
                        raise BodyYolkSegmentationError(f"unknown split name {s!r}")
                stem, split = (p.b, sb) if SPLIT_PRIORITY[sb] > SPLIT_PRIORITY[sa] else (p.a, sa)
                out.append(PairResolution(
                    **base, action="exclude", excluded_stem=stem, excluded_from_split=split,
                    reason=f"{verdict} near-duplicate crosses {sa}/{sb}; conservative exclusion from {split}"))
        return out

    @staticmethod
    def excluded_stems(resolutions: Iterable[PairResolution]) -> Set[str]:
        return {r.excluded_stem for r in resolutions if r.action == "exclude"}
