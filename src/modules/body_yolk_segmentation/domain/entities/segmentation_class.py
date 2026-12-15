"""Label values of the 3-class body / yolk-sac label map."""

from enum import IntEnum


class SegmentationClass(IntEnum):
    """Class indices stored in the prepared masks and predicted by Model 1.

    Derived binary masks:
        whole body (yolk included) = label > BACKGROUND
        yolk sac                   = label == YOLK
    """

    BACKGROUND = 0
    BODY = 1  # body excluding the yolk sac
    YOLK = 2

    @classmethod
    def count(cls) -> int:
        return len(cls)
