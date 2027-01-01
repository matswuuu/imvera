"""Module boundaries from AGENTS.md, checked on the real import graph."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import imvera

PACKAGE_DIR = Path(imvera.__file__).parent

# The catalog layer must keep working with every AI model removed.
CATALOG_PACKAGES = ["config", "storage", "scanner", "hashing", "metadata", "catalog"]
FORBIDDEN_FOR_CATALOG = ("imvera.tagging", "imvera.quality", "onnxruntime", "torch", "openai")
HEAVY_ML_MODULES = ("onnxruntime", "torch", "cv2", "openai")


@pytest.mark.parametrize("package", CATALOG_PACKAGES)
def test_catalog_layer_does_not_load_intelligence_or_ml(package: str) -> None:
    """Import the package in a fresh interpreter and inspect everything it pulled in."""
    code = (
        "import sys, importlib\n"
        f"importlib.import_module('imvera.{package}')\n"
        "print('\\n'.join(sorted(sys.modules)))\n"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()

    offending = [
        m
        for m in loaded
        if m.split(".")[0] in HEAVY_ML_MODULES or m.startswith(FORBIDDEN_FOR_CATALOG)
    ]
    assert offending == []


def module_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:  # module level only; imports inside functions are lazy
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_heavy_ml_runtimes_are_only_imported_lazily() -> None:
    offenders = {
        str(path.relative_to(PACKAGE_DIR)): sorted(
            name for name in module_level_imports(path) if name.split(".")[0] in HEAVY_ML_MODULES
        )
        for path in PACKAGE_DIR.rglob("*.py")
    }

    assert {file: names for file, names in offenders.items() if names} == {}


def test_duplicate_detection_does_not_depend_on_ranking() -> None:
    """Grouping and best-image ranking stay in separate modules."""
    for path in (PACKAGE_DIR / "deduplication").rglob("*.py"):
        imports = module_level_imports(path)
        assert not any(name.startswith("imvera.quality") for name in imports), path


def test_workers_only_decide_when_to_run() -> None:
    """The CLI wires the steps into `imvera watch`; workers import no feature package."""
    allowed = ("imvera.workers", "imvera.config", "imvera.errors")
    for path in (PACKAGE_DIR / "workers").rglob("*.py"):
        imports = {name for name in module_level_imports(path) if name.startswith("imvera")}
        assert all(name.startswith(allowed) for name in imports), (path, imports)


def test_migrating_the_catalog_loads_no_models_or_ml(tmp_path: Path) -> None:
    """migrations/env.py imports every schema module, including tagging's."""
    code = (
        "import sys, pathlib\n"
        "from imvera.storage import upgrade_database\n"
        f"upgrade_database(pathlib.Path({str(tmp_path / 'catalog.db')!r}))\n"
        "print('\\n'.join(sorted(sys.modules)))\n"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()

    offending = [
        m
        for m in loaded
        if m.split(".")[0] in HEAVY_ML_MODULES or m.startswith("imvera.tagging.models")
    ]
    assert offending == []
