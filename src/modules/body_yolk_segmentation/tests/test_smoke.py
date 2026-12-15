"""Smoke tests verifying the body / yolk-sac segmentation module compiles and imports cleanly."""

import importlib

from src.modules.body_yolk_segmentation import __main__ as module_main
from src.shared.exceptions import AppBaseError


def test_body_yolk_segmentation_layers_import_cleanly() -> None:
    for package_name in (
        "src.modules.body_yolk_segmentation",
        "src.modules.body_yolk_segmentation.domain",
        "src.modules.body_yolk_segmentation.domain.entities",
        "src.modules.body_yolk_segmentation.application",
        "src.modules.body_yolk_segmentation.application.dtos",
        "src.modules.body_yolk_segmentation.application.interfaces",
        "src.modules.body_yolk_segmentation.application.use_cases",
        "src.modules.body_yolk_segmentation.infrastructure",
    ):
        assert importlib.import_module(package_name) is not None


def test_domain_and_application_are_stdlib_only() -> None:
    import ast
    import pathlib
    import sys

    root = pathlib.Path(importlib.import_module("src.modules.body_yolk_segmentation").__file__).parent
    allowed_prefixes = ("src.shared", "src.modules.body_yolk_segmentation.domain",
                        "src.modules.body_yolk_segmentation.application", "__future__")
    stdlib = set(getattr(sys, "stdlib_module_names", ())) or {
        "abc", "ast", "collections", "dataclasses", "enum", "hashlib", "json", "math", "typing"}
    for layer in ("domain", "application"):
        for path in (root / layer).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    ok = name.startswith(allowed_prefixes) or name.split(".")[0] in stdlib
                    if layer == "domain":
                        ok = ok and not name.startswith("src.modules.body_yolk_segmentation.application")
                    assert ok, f"{path.relative_to(root)} imports {name}"


def test_no_sibling_module_imports() -> None:
    import pathlib

    root = pathlib.Path(importlib.import_module("src.modules.body_yolk_segmentation").__file__).parent
    import ast

    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                if name.startswith("src.modules."):
                    assert name.startswith("src.modules.body_yolk_segmentation"), f"{path} imports {name}"


def test_body_yolk_segmentation_main_callable() -> None:
    assert callable(module_main.main)
    module_main.main()


def test_body_yolk_segmentation_error_is_app_error() -> None:
    from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
        BodyYolkSegmentationError,
    )

    assert issubclass(BodyYolkSegmentationError, AppBaseError)
