"""Module-specific error type."""

from src.shared.exceptions import AppBaseError


class DisseminationError(AppBaseError):
    """Raised when the dissemination module cannot use its inputs."""
