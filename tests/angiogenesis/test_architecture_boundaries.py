"""AST-based Clean Architecture boundary tests for `src/modules/angiogenesis/`.

We enforce the exact dependency rules:
    1. `domain/` never imports `torch`, `monai`, `cv2`, `tifffile`, `matplotlib`,
       `vessel_metrics`, `skimage`, `application/`, `infrastructure/`,
       `presentation/`, or sibling modules, and never performs file I/O.
    2. `application/` uses `interfaces/` (never `ports/`), imports only from
       `domain/`, `application/`, Python standard library, and optional `numpy`
       type hints, and keeps `AnalysisConfigDTO` free of implementation-specific
       filter or segmentation tuning parameters.
    3. `presentation/` imports ONLY `AnalyzeAngiogenesisUseCase`, DTOs from
       `application/dtos.py`, and Python standard library — NEVER
       `application/interfaces/` or `infrastructure/`.
"""

from __future__ import annotations

import ast
from dataclasses import fields
import sys
from pathlib import Path

from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO
from src.modules.angiogenesis.presentation.cli import build_arg_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
ANGIO_ROOT = REPO_ROOT / "src" / "modules" / "angiogenesis"
STDLIB_MODULES = set(sys.stdlib_module_names) | {"__future__"}

FORBIDDEN_LIBRARIES = {
    "torch",
    "monai",
    "cv2",
    "tifffile",
    "matplotlib",
    "vessel_metrics",
    "vendor",
    "skimage",
}

FORBIDDEN_IMPLEMENTATION_CONFIG_FIELDS = {
    "vessel_filter_method",
    "clahe_clip_limit",
    "vessel_sigmas",
    "min_vessel_object_px",
    "min_tumor_object_px",
    "skeleton_prune_px",
    "max_hole_area_px",
}


def _python_files_in(folder: Path) -> list[Path]:
    """Return all `.py` files inside `folder`, excluding `__pycache__`."""
    return sorted(p for p in folder.rglob("*.py") if "__pycache__" not in p.parts)


def _extract_imports(py_file: Path) -> list[str]:
    """Parse a Python file's AST and list every imported module name."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.append(node.module)
    return modules


def test_application_uses_interfaces_folder_never_ports() -> None:
    """Application contracts folder must be named `interfaces`, never `ports`."""
    assert (ANGIO_ROOT / "application" / "interfaces").is_dir()
    assert not (ANGIO_ROOT / "application" / "ports").exists()


def test_analysis_config_dto_contains_only_scientific_business_rules() -> None:
    """`AnalysisConfigDTO` must contain only algorithm-agnostic scientific rules."""
    field_names = {f.name for f in fields(AnalysisConfigDTO)}
    expected_scientific_fields = {
        "yolk_expansion_ratio",
        "clip_roi_to_body",
        "pixel_size_um",
        "border_exclusion_px",
        "tumor_direction_angle_deg",
        "max_tumor_sprout_distance_px",
        "contact_margin_px",
    }

    assert field_names.isdisjoint(FORBIDDEN_IMPLEMENTATION_CONFIG_FIELDS)
    assert field_names == expected_scientific_fields

    parser = build_arg_parser()
    option_strings = set(parser._option_string_actions.keys())
    assert "--max-tumor-sprout-distance-px" in option_strings
    assert "--vessel-filter" not in option_strings


def test_domain_has_zero_forbidden_imports_and_zero_file_io() -> None:
    """Domain must only use stdlib, numpy, scipy, and own domain modules."""
    domain_dir = ANGIO_ROOT / "domain"
    py_files = _python_files_in(domain_dir)
    assert py_files, "Expected Python files in src/modules/angiogenesis/domain/"

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(ANGIO_ROOT)
        for mod in _extract_imports(py_file):
            top = mod.split(".")[0]
            if top in FORBIDDEN_LIBRARIES or top == "pathlib":
                violations.append(f"{rel} imports forbidden module '{mod}'")
                continue
            allowed = (
                top in STDLIB_MODULES
                or top in {"numpy", "scipy"}
                or mod.startswith("src.modules.angiogenesis.domain")
            )
            if not allowed:
                violations.append(f"{rel} imports unauthorized module '{mod}'")

        # Also check that `open(...)` is never called inside Domain.
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "open":
                    violations.append(f"{rel} calls builtin open() for file I/O")

    assert not violations, "Domain Clean Architecture violations:\n" + "\n".join(
        violations
    )


def test_application_imports_only_domain_stdlib_and_numpy_types() -> None:
    """Application must never import infrastructure, presentation, or ML/imaging libs."""
    app_dir = ANGIO_ROOT / "application"
    py_files = _python_files_in(app_dir)
    assert py_files, "Expected Python files in src/modules/angiogenesis/application/"

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(ANGIO_ROOT)
        for mod in _extract_imports(py_file):
            top = mod.split(".")[0]
            if top in FORBIDDEN_LIBRARIES:
                violations.append(f"{rel} imports forbidden library '{mod}'")
                continue
            allowed = (
                top in STDLIB_MODULES
                or top == "numpy"
                or mod.startswith("src.modules.angiogenesis.domain")
                or mod.startswith("src.modules.angiogenesis.application")
            )
            if not allowed:
                violations.append(f"{rel} imports unauthorized module '{mod}'")

    assert not violations, "Application Clean Architecture violations:\n" + "\n".join(
        violations
    )


def test_presentation_imports_only_use_case_dtos_and_stdlib() -> None:
    """Presentation must never import `application/interfaces` or `infrastructure`."""
    pres_dir = ANGIO_ROOT / "presentation"
    py_files = _python_files_in(pres_dir)
    assert py_files, "Expected Python files in src/modules/angiogenesis/presentation/"

    allowed_app_modules = {
        "src.modules.angiogenesis.application.dtos",
        "src.modules.angiogenesis.application.use_cases.analyze_angiogenesis",
    }

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(ANGIO_ROOT)
        for mod in _extract_imports(py_file):
            top = mod.split(".")[0]
            if mod.startswith("src.modules.angiogenesis.application.interfaces"):
                violations.append(f"{rel} illegally imports interface '{mod}'")
            elif mod.startswith("src.modules.angiogenesis.infrastructure"):
                violations.append(f"{rel} illegally imports infrastructure '{mod}'")
            elif mod == "src.modules.angiogenesis.composition_root":
                violations.append(f"{rel} illegally imports composition_root")
            elif not (top in STDLIB_MODULES or mod in allowed_app_modules):
                violations.append(f"{rel} imports unauthorized module '{mod}'")

    assert not violations, "Presentation Clean Architecture violations:\n" + "\n".join(
        violations
    )
