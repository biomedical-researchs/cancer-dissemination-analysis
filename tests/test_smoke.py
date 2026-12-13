"""Smoke tests verifying the clean repository skeleton imports cleanly."""

import config
from src.shared.exceptions import AppBaseError


def test_config_base_dir_exists():
    assert config.BASE_DIR.exists()
    assert config.DATA_DIR == config.BASE_DIR / "data"
    assert config.RESULTS_DIR == config.DATA_DIR / "test_results"


def test_base_exception_inherits_from_exception():
    assert issubclass(AppBaseError, Exception)
