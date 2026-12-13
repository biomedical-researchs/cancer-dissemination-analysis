"""Smoke tests verifying the angiogenesis module compiles and imports cleanly."""

import importlib

from src.modules.angiogenesis import __main__ as module_main
from src.shared.exceptions import AppBaseError


def test_angiogenesis_layers_import_cleanly() -> None:
    for package_name in (
        "src.modules.angiogenesis",
        "src.modules.angiogenesis.domain",
        "src.modules.angiogenesis.domain.entities",
        "src.modules.angiogenesis.application",
        "src.modules.angiogenesis.application.dtos",
        "src.modules.angiogenesis.application.interfaces",
        "src.modules.angiogenesis.application.use_cases",
        "src.modules.angiogenesis.infrastructure",
    ):
        assert importlib.import_module(package_name) is not None


def test_angiogenesis_main_callable() -> None:
    assert callable(module_main.main)
    module_main.main()


def test_angiogenesis_shared_exception_available() -> None:
    assert issubclass(AppBaseError, Exception)
