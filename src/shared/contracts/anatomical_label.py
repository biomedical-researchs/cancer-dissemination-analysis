"""Label values of the anatomical (body / yolk-sac) segmentation map."""

from enum import IntEnum


class AnatomicalLabel(IntEnum):
    """Values stored in ``AnatomicalSegmentation.label_map``.

    whole body (yolk included) = label > BACKGROUND
    body excluding yolk sac    = label == BODY_EXCLUDING_YOLK
    yolk sac                   = label == YOLK
    """

    BACKGROUND = 0
    BODY_EXCLUDING_YOLK = 1
    YOLK = 2
