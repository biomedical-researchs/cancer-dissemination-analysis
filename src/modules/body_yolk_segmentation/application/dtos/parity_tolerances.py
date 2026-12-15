"""Fixed numerical tolerances of the CPU-GPU inference parity check."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class ParityTolerances:
    """Predefined before any parity data was seen; do not loosen them to make a check pass.

    Per image, CPU output compared with the GPU reference output:
        max_abs_probability_diff     largest |p_cpu - p_gpu| over all pixels and classes
        max_label_disagreement       fraction of pixels whose arg-max label differs
                                     (5e-4 is about 97 of 194,560 pixels)
        min_dice_vs_reference        Dice of CPU vs GPU masks for body, whole body and yolk
        max_reference_dice_abs_diff  |Dice(CPU, annotation) - Dice(GPU, annotation)| per region

    The GPU reference runs with PyTorch's default settings, the ones that produced
    the validated results; TF32 convolutions on Ampere-class GPUs explain
    probability differences of the order of 1e-3.
    """

    max_abs_probability_diff: float = 1e-2
    max_label_disagreement: float = 5e-4
    min_dice_vs_reference: float = 0.999
    max_reference_dice_abs_diff: float = 1e-3

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)
