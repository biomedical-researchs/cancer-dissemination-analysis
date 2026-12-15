"""Module-specific error type."""

from src.shared.exceptions import AppBaseError


class BodyYolkSegmentationError(AppBaseError):
    """Raised for invalid inputs, configurations or data-integrity violations in Model 1."""
