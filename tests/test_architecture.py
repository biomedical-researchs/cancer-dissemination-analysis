"""Static checks of the modular-monolith rules (AST only; runs in CI without third-party packages)."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODULES = sorted(p.name for p in (SRC / "modules").iterdir() if (p / "__init__.py").is_file())
STDLIB = set(sys.stdlib_module_names) | {"__future__"}


def imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


def py_files(directory: Path):
    return [p for p in directory.rglob("*.py") if "__pycache__" not in p.parts]


def test_modules_never_import_each_other():
    bad = []
    for module in MODULES:
        for path in py_files(SRC / "modules" / module):
            for name in imports(path):
                parts = name.split(".")
                if parts[:2] == ["src", "modules"] and len(parts) > 2 and parts[2] != module:
                    bad.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not bad, "\n".join(bad)


def test_domain_and_application_layers_use_stdlib_and_shared_only():
    bad = []
    for module in MODULES:
        for layer in ("domain", "application"):
            allowed_own = [f"src.modules.{module}.domain"] + ([f"src.modules.{module}.application"]
                                                              if layer == "application" else [])
            for path in py_files(SRC / "modules" / module / layer):
                for name in imports(path):
                    top = name.split(".")[0]
                    if top in STDLIB or name == "src.shared" or name.startswith("src.shared."):
                        continue
                    if module == "angiogenesis" and (
                        (layer == "domain" and top in {"numpy", "scipy"})
                        or (layer == "application" and top == "numpy")
                    ):
                        continue
                    if any(name == a or name.startswith(a + ".") for a in allowed_own):
                        continue
                    bad.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not bad, "\n".join(bad)


def test_shared_is_stdlib_only_and_independent_of_modules():
    bad = []
    for path in py_files(SRC / "shared"):
        for name in imports(path):
            if name.split(".")[0] in STDLIB or name.startswith("src.shared"):
                continue
            bad.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not bad, "\n".join(bad)


def test_presentation_never_imports_module_infrastructure():
    bad = [f"{p.relative_to(ROOT)} imports {n}" for p in py_files(SRC / "presentation") for n in imports(p)
           if n.startswith("src.modules.") and ".infrastructure" in n]
    assert not bad, "\n".join(bad)
