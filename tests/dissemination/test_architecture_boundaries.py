"""Clean Architecture boundaries for the dissemination module (same rules as angiogenesis)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "src" / "modules" / "dissemination"
STDLIB = set(sys.stdlib_module_names) | {"__future__"}
FORBIDDEN = {"torch", "monai", "cv2", "tifffile", "matplotlib", "vessel_metrics", "skimage"}


def _imports(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append(node.module)
    return out


def _files(sub: str) -> list[Path]:
    files = [p for p in (ROOT / sub).rglob("*.py") if "__pycache__" not in p.parts]
    assert files, f"no files in {sub}"
    return files


def test_layer_folders_match_angiogenesis():
    for sub in ("domain", "application/interfaces", "application/use_cases", "infrastructure", "presentation"):
        assert (ROOT / sub).is_dir(), sub
    assert (ROOT / "composition_root.py").is_file()
    assert (ROOT / "__main__.py").is_file()


def test_domain_uses_only_stdlib_numpy_scipy_and_shared_domain():
    bad = []
    for f in _files("domain"):
        for m in _imports(f):
            top = m.split(".")[0]
            ok = (top in STDLIB and top != "pathlib") or top in {"numpy", "scipy"} or m.startswith(
                ("src.modules.dissemination.domain", "src.shared.domain", "src.shared.exceptions"))
            if not ok or top in FORBIDDEN:
                bad.append(f"{f.relative_to(REPO)} imports {m}")
    assert not bad, "\n".join(bad)


def test_application_imports_no_infrastructure_or_imaging_libraries():
    allowed = ("src.modules.dissemination.domain", "src.modules.dissemination.application",
               "src.shared.domain", "src.shared.dtos", "src.shared.interfaces", "src.shared.exceptions")
    bad = []
    for f in _files("application"):
        for m in _imports(f):
            top = m.split(".")[0]
            if top in FORBIDDEN or not (top in STDLIB or top == "numpy" or m.startswith(allowed)):
                bad.append(f"{f.relative_to(REPO)} imports {m}")
    assert not bad, "\n".join(bad)


def test_presentation_imports_only_use_case_and_dtos():
    allowed = {"src.modules.dissemination.application.dtos",
               "src.modules.dissemination.application.use_cases.analyze_dissemination",
               "src.shared.dtos"}
    bad = [f"{f.relative_to(REPO)} imports {m}" for f in _files("presentation") for m in _imports(f)
           if not (m.split(".")[0] in STDLIB or m in allowed)]
    assert not bad, "\n".join(bad)


def test_config_dto_has_no_implementation_knobs():
    from dataclasses import fields

    from src.modules.dissemination.application.dtos import DisseminationConfigDTO

    names = {f.name for f in fields(DisseminationConfigDTO)}
    assert names.isdisjoint({"high_k", "low_k", "smoothing_sigma", "min_tumor_object_px"})
