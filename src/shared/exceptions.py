"""Project-specific shared exception hierarchy.

Dependency rule:
    Pure Python standard library only. Must have zero external dependencies
    and must not import from `src/modules/` or `src/presentation/`.
"""


class AppBaseError(Exception):
    """Base exception for all domain and application errors."""
