"""AST-based Clean Architecture boundary tests for angiogenesis and `src/shared/`.

Rules we enforce:
    1. Angiogenesis `domain/` uses only stdlib, numpy, scipy, its own domain,
       `src.shared.domain`, and `src.shared.exceptions`. No file I/O.
    2. Angiogenesis `application/` uses `interfaces/` (never `ports/`) and
       imports only stdlib, numpy type hints, its own domain and application,
       `src.shared.domain`, `src.shared.dtos`, `src.shared.interfaces`, and
       `src.shared.exceptions`. `AnalysisConfigDTO` holds only scientific rules.
    3. Angiogenesis `presentation/` imports only its Use Case, its DTOs,
       `src.shared.dtos`, and stdlib. Never interfaces or infrastructure.
    4. `src/shared/domain/` uses only stdlib, numpy, `src.shared.domain`, and
       `src.shared.exceptions`. No file I/O.
    5. `src/shared/interfaces/` uses only stdlib, `src.shared.domain`,
       `src.shared.dtos`, and numpy inside `TYPE_CHECKING`.
    6. Only `src/shared/infrastructure/` may import ML or imaging libraries.
    7. `src/modules/angiogenesis/` and `src/modules/dissemination/` never
       import each other, and `src/shared/` never imports any module.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import fields
from pathlib import Path

from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO
from src.modules.angiogenesis.presentation.cli import build_arg_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULES_ROOT = REPO_ROOT / "src" / "modules"
ANGIO_ROOT = MODULES_ROOT / "angiogenesis"
DISSEM_ROOT = MODULES_ROOT / "dissemination"
SHARED_ROOT = REPO_ROOT / "src" / "shared"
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

# Libraries allowed in `src/shared/` only inside `infrastructure/`.
SHARED_INFRA_ONLY_LIBRARIES = {"torch", "monai", "cv2", "tifffile", "scipy", "skimage"}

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


def _is_type_checking_test(node: ast.expr) -> bool:
    """Return True for `if TYPE_CHECKING:` or `if typing.TYPE_CHECKING:`."""
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    if isinstance(node, ast.Attribute):
        return node.attr == "TYPE_CHECKING"
    return False


def _collect_imports(py_file: Path) -> tuple[list[str], list[str]]:
    """Return (runtime imports, imports inside `if TYPE_CHECKING:` blocks)."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    runtime: list[str] = []
    type_only: list[str] = []

    def visit(node: ast.AST, in_type_block: bool) -> None:
        if isinstance(node, ast.If) and _is_type_checking_test(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, in_type_block)
            return
        target = type_only if in_type_block else runtime
        if isinstance(node, ast.Import):
            target.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            target.append(node.module)
        for child in ast.iter_child_nodes(node):
            visit(child, in_type_block)

    visit(tree, False)
    return runtime, type_only


def _extract_imports(py_file: Path) -> list[str]:
    """List every imported module name (runtime and type-only)."""
    runtime, type_only = _collect_imports(py_file)
    return runtime + type_only


def _starts_with_any(mod: str, prefixes: tuple[str, ...]) -> bool:
    """Return True when `mod` equals or sits under any of `prefixes`."""
    return any(mod == p or mod.startswith(p + ".") for p in prefixes)


def _file_io_violations(py_file: Path, rel: Path) -> list[str]:
    """Report builtin `open(...)` calls and `pathlib` imports."""
    violations: list[str] = []
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "open":
                violations.append(f"{rel} calls builtin open() for file I/O")
    for mod in _extract_imports(py_file):
        if mod.split(".")[0] == "pathlib":
            violations.append(f"{rel} imports pathlib (file I/O is not allowed)")
    return violations


# --------------------------------------------------------------------------
# Angiogenesis module boundaries
# --------------------------------------------------------------------------


def test_application_uses_interfaces_folder_never_ports() -> None:
    """Contract folders must be named `interfaces`, never `ports`."""
    assert (ANGIO_ROOT / "application" / "interfaces").is_dir()
    assert not (ANGIO_ROOT / "application" / "ports").exists()
    assert (SHARED_ROOT / "interfaces").is_dir()
    assert not (SHARED_ROOT / "ports").exists()


def test_shared_primitives_are_not_duplicated_in_angiogenesis() -> None:
    """Moved files must live only in `src/shared/`."""
    moved = [
        ANGIO_ROOT / "application" / "interfaces" / "image_loader.py",
        ANGIO_ROOT / "application" / "interfaces" / "anatomy_segmenter.py",
        ANGIO_ROOT / "application" / "interfaces" / "tumor_segmenter.py",
        ANGIO_ROOT / "infrastructure" / "loaders" / "tiff_image_loader.py",
        ANGIO_ROOT / "infrastructure" / "segmenters" / "monai_anatomy_segmenter.py",
        ANGIO_ROOT / "infrastructure" / "segmenters" / "adaptive_tumor_segmenter.py",
    ]
    leftovers = [str(p.relative_to(REPO_ROOT)) for p in moved if p.exists()]
    assert not leftovers, "Duplicated shared files:\n" + "\n".join(leftovers)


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
    """Angiogenesis domain uses only stdlib, numpy, scipy, own domain, and shared domain."""
    py_files = _python_files_in(ANGIO_ROOT / "domain")
    assert py_files, "Expected Python files in src/modules/angiogenesis/domain/"

    allowed_prefixes = (
        "src.modules.angiogenesis.domain",
        "src.shared.domain",
        "src.shared.exceptions",
    )
    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        for mod in _extract_imports(py_file):
            top = mod.split(".")[0]
            if top in FORBIDDEN_LIBRARIES:
                violations.append(f"{rel} imports forbidden module '{mod}'")
                continue
            allowed = (
                (top in STDLIB_MODULES and top != "pathlib")
                or top in {"numpy", "scipy"}
                or _starts_with_any(mod, allowed_prefixes)
            )
            if not allowed:
                violations.append(f"{rel} imports unauthorized module '{mod}'")
        violations.extend(_file_io_violations(py_file, rel))

    assert not violations, "Domain Clean Architecture violations:\n" + "\n".join(
        violations
    )


def test_application_imports_only_domain_shared_stdlib_and_numpy_types() -> None:
    """Application never imports infrastructure, presentation, or ML/imaging libs."""
    py_files = _python_files_in(ANGIO_ROOT / "application")
    assert py_files, "Expected Python files in src/modules/angiogenesis/application/"

    allowed_prefixes = (
        "src.modules.angiogenesis.domain",
        "src.modules.angiogenesis.application",
        "src.shared.domain",
        "src.shared.dtos",
        "src.shared.interfaces",
        "src.shared.exceptions",
    )
    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        for mod in _extract_imports(py_file):
            top = mod.split(".")[0]
            if top in FORBIDDEN_LIBRARIES:
                violations.append(f"{rel} imports forbidden library '{mod}'")
                continue
            allowed = (
                top in STDLIB_MODULES
                or top == "numpy"
                or _starts_with_any(mod, allowed_prefixes)
            )
            if not allowed:
                violations.append(f"{rel} imports unauthorized module '{mod}'")

    assert not violations, "Application Clean Architecture violations:\n" + "\n".join(
        violations
    )


def test_presentation_imports_only_use_case_dtos_and_stdlib() -> None:
    """Presentation never imports interfaces or infrastructure (own or shared)."""
    py_files = _python_files_in(ANGIO_ROOT / "presentation")
    assert py_files, "Expected Python files in src/modules/angiogenesis/presentation/"

    allowed_modules = {
        "src.modules.angiogenesis.application.dtos",
        "src.modules.angiogenesis.application.use_cases.analyze_angiogenesis",
        "src.shared.dtos",
    }

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        for mod in _extract_imports(py_file):
            top = mod.split(".")[0]
            if _starts_with_any(
                mod,
                ("src.modules.angiogenesis.application.interfaces", "src.shared.interfaces"),
            ):
                violations.append(f"{rel} illegally imports interface '{mod}'")
            elif _starts_with_any(
                mod,
                ("src.modules.angiogenesis.infrastructure", "src.shared.infrastructure"),
            ):
                violations.append(f"{rel} illegally imports infrastructure '{mod}'")
            elif mod == "src.modules.angiogenesis.composition_root":
                violations.append(f"{rel} illegally imports composition_root")
            elif not (top in STDLIB_MODULES or mod in allowed_modules):
                violations.append(f"{rel} imports unauthorized module '{mod}'")

    assert not violations, "Presentation Clean Architecture violations:\n" + "\n".join(
        violations
    )


# --------------------------------------------------------------------------
# Shared layer boundaries
# --------------------------------------------------------------------------


def test_shared_domain_uses_only_stdlib_numpy_and_shared_exceptions() -> None:
    """`src/shared/domain/` is pure: stdlib, numpy, and shared exceptions. No file I/O."""
    py_files = _python_files_in(SHARED_ROOT / "domain")
    assert py_files, "Expected Python files in src/shared/domain/"

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        for mod in _extract_imports(py_file):
            top = mod.split(".")[0]
            allowed = (
                (top in STDLIB_MODULES and top != "pathlib")
                or top == "numpy"
                or _starts_with_any(mod, ("src.shared.domain", "src.shared.exceptions"))
            )
            if not allowed:
                violations.append(f"{rel} imports unauthorized module '{mod}'")
        violations.extend(_file_io_violations(py_file, rel))

    assert not violations, "Shared domain violations:\n" + "\n".join(violations)


def test_shared_interfaces_use_only_shared_domain_dtos_and_type_hints() -> None:
    """`src/shared/interfaces/` imports only shared domain, shared DTOs, and stdlib.

    NumPy is allowed only inside `if TYPE_CHECKING:` blocks.
    """
    py_files = _python_files_in(SHARED_ROOT / "interfaces")
    assert py_files, "Expected Python files in src/shared/interfaces/"

    allowed_prefixes = ("src.shared.domain", "src.shared.dtos")
    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        runtime, type_only = _collect_imports(py_file)
        for mod in runtime:
            top = mod.split(".")[0]
            if not (top in STDLIB_MODULES or _starts_with_any(mod, allowed_prefixes)):
                violations.append(f"{rel} imports unauthorized runtime module '{mod}'")
        for mod in type_only:
            top = mod.split(".")[0]
            if not (
                top in STDLIB_MODULES
                or top == "numpy"
                or _starts_with_any(mod, allowed_prefixes)
            ):
                violations.append(f"{rel} imports unauthorized type-only module '{mod}'")

    assert not violations, "Shared interfaces violations:\n" + "\n".join(violations)


def test_shared_dtos_and_exceptions_use_only_stdlib() -> None:
    """`src/shared/dtos.py` and `src/shared/exceptions.py` are pure stdlib."""
    violations: list[str] = []
    for py_file in (SHARED_ROOT / "dtos.py", SHARED_ROOT / "exceptions.py"):
        rel = py_file.relative_to(REPO_ROOT)
        for mod in _extract_imports(py_file):
            if mod.split(".")[0] not in STDLIB_MODULES:
                violations.append(f"{rel} imports non-stdlib module '{mod}'")
    assert not violations, "\n".join(violations)


def test_only_shared_infrastructure_imports_ml_and_imaging_libraries() -> None:
    """torch, monai, cv2, tifffile, scipy, skimage stay inside `src/shared/infrastructure/`."""
    infra_dir = SHARED_ROOT / "infrastructure"
    violations: list[str] = []
    for py_file in _python_files_in(SHARED_ROOT):
        if infra_dir in py_file.parents:
            continue
        rel = py_file.relative_to(REPO_ROOT)
        for mod in _extract_imports(py_file):
            if mod.split(".")[0] in SHARED_INFRA_ONLY_LIBRARIES:
                violations.append(f"{rel} imports '{mod}' outside shared infrastructure")
    assert not violations, "\n".join(violations)


def test_shared_never_imports_feature_modules() -> None:
    """`src/shared/` must stay independent of every feature module."""
    violations = [
        f"{py_file.relative_to(REPO_ROOT)} imports '{mod}'"
        for py_file in _python_files_in(SHARED_ROOT)
        for mod in _extract_imports(py_file)
        if _starts_with_any(mod, ("src.modules", "src.presentation"))
    ]
    assert not violations, "\n".join(violations)


# --------------------------------------------------------------------------
# Module isolation
# --------------------------------------------------------------------------


def test_angiogenesis_and_dissemination_never_import_each_other() -> None:
    """Feature modules may share `src/shared/`, but never import each other."""
    pairs = (
        (ANGIO_ROOT, "src.modules.dissemination"),
        (DISSEM_ROOT, "src.modules.angiogenesis"),
    )
    violations: list[str] = []
    for root, forbidden in pairs:
        py_files = _python_files_in(root)
        assert py_files, f"Expected Python files in {root.relative_to(REPO_ROOT)}"
        for py_file in py_files:
            for mod in _extract_imports(py_file):
                if _starts_with_any(mod, (forbidden,)):
                    violations.append(
                        f"{py_file.relative_to(REPO_ROOT)} imports '{mod}'"
                    )
    assert not violations, "Module isolation violations:\n" + "\n".join(violations)
