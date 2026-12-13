"""Smoke tests verifying the dissemination module compiles and imports cleanly."""

import importlib

from src.modules.dissemination import __main__ as module_main
from src.shared.exceptions import AppBaseError


def test_dissemination_layers_import_cleanly() -> None:
    for package_name in (
        "src.modules.dissemination",
        "src.modules.dissemination.domain",
        "src.modules.dissemination.domain.entities",
        "src.modules.dissemination.application",
        "src.modules.dissemination.application.dtos",
        "src.modules.dissemination.application.interfaces",
        "src.modules.dissemination.application.use_cases",
        "src.modules.dissemination.infrastructure",
    ):
        assert importlib.import_module(package_name) is not None


def test_dissemination_main_callable() -> None:
    assert callable(module_main.main)
    module_main.main()


def test_dissemination_shared_exception_available() -> None:
    assert issubclass(AppBaseError, Exception)
