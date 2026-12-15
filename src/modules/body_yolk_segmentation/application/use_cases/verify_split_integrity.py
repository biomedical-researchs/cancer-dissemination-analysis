"""Leakage and integrity checks on a frozen train / val / test split."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from src.modules.body_yolk_segmentation.application.dtos.split_integrity_report import SplitIntegrityReport
from src.modules.body_yolk_segmentation.application.dtos.split_sample import SplitSample

VALID_SPLITS = ("train", "val", "test")


class VerifySplitIntegrityUseCase:
    """Checks that no biological or technical unit is shared between splits.

    Invariants (each violation is reported, nothing is modified):
        * every stem appears once and has a valid split name;
        * each value of every grouping key (group, fish, experiment, imaging date)
          occurs in a single split;
        * exact duplicates (identical source BMP, identical prepared image or
          identical prepared mask checksums) never span two splits;
        * every confirmed duplicate pair shares a split.
    """

    def __init__(
        self,
        grouping_keys: Sequence[str] = ("group_id", "fish_key", "experiment", "date_iso"),
        checksum_keys: Sequence[str] = ("source_image_sha256", "image_sha256", "mask_sha256"),
    ) -> None:
        self._grouping_keys = tuple(grouping_keys)
        self._checksum_keys = tuple(checksum_keys)

    def execute(
        self,
        samples: Iterable[SplitSample],
        confirmed_duplicate_pairs: Iterable[Tuple[str, str]] = (),
    ) -> SplitIntegrityReport:
        samples = list(samples)
        violations: List[str] = []
        checked: List[str] = ["unique_stems", "valid_split_names"]

        stem_counts = Counter(s.stem for s in samples)
        repeated = sorted(stem for stem, n in stem_counts.items() if n > 1)
        if repeated:
            violations.append(f"stem listed more than once: {repeated[:10]}")
        invalid = sorted({s.split for s in samples} - set(VALID_SPLITS))
        if invalid:
            violations.append(f"invalid split names: {invalid}")

        for key in self._grouping_keys + self._checksum_keys:
            checked.append(f"{key}_in_single_split")
            splits_of: Dict[str, Set[str]] = defaultdict(set)
            for s in samples:
                value = getattr(s, key)
                if value:
                    splits_of[value].add(s.split)
            leaking = sorted(v for v, sp in splits_of.items() if len(sp) > 1)
            if leaking:
                kind = "exact duplicate" if key in self._checksum_keys else "leakage"
                violations.append(f"{kind}: {len(leaking)} value(s) of {key} span several splits, e.g. {leaking[:5]}")

        checked.append("confirmed_duplicates_in_single_split")
        split_of = {s.stem: s.split for s in samples}
        for a, b in confirmed_duplicate_pairs:
            if a in split_of and b in split_of and split_of[a] != split_of[b]:
                violations.append(f"confirmed duplicate across splits: {a} ({split_of[a]}) / {b} ({split_of[b]})")

        counts = Counter(s.split for s in samples)
        return SplitIntegrityReport(
            samples_per_split={k: counts.get(k, 0) for k in VALID_SPLITS},
            checked_invariants=checked,
            violations=violations,
        )
