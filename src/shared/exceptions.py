"""Project-specific shared exception hierarchy.

Dependency rule:
    Pure Python standard library only. Must have zero external dependencies
    and must not import from `src/modules/` or `src/presentation/`.
"""


class AppBaseError(Exception):
    """Base exception for all domain and application errors."""


class InvalidImageError(AppBaseError):
    """An input image cannot be processed (unreadable, unsupported pixel type, size or layout).

    Raised instead of silently converting, resizing or cropping the image.
    """


class ModelArtifactError(AppBaseError):
    """A trained-model artifact is missing, corrupted, or not the validated one."""


class ContractViolationError(AppBaseError):
    """Data exchanged between modules does not satisfy its shared contract."""
