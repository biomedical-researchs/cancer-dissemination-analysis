"""Shared exception types for the whole project.

Rule: this file uses only the Python standard library.
"""


class AppBaseError(Exception):
    """Base class for all project errors."""


class InvalidImageError(AppBaseError):
    """An input image cannot be used (bad shape, missing channel, or unreadable)."""
