"""Architecture test: enforce the layer import rules of ``docs/architecture.md`` section 1.

Contract
--------
The ``marathon_coach`` package is split into layers. Each layer may import only
the layers listed for it in ``ALLOWED_LAYER_DEPENDENCIES``:

* ``utils``    -> nothing from the package
* ``backend``  -> ``utils``
* ``frontend`` -> ``utils``
* ``evals``    -> ``utils``, ``backend``
* ``launcher`` -> ``utils``, ``backend``, ``frontend``

Consequences that this file checks:

1. ``utils`` is generic and never depends on application code.
2. ``backend`` and ``frontend`` never import each other (they talk over HTTP).
3. Nothing imports ``evals``, so the evals package can be deleted safely.
4. Nothing inside the package imports ``launcher``; only the repository-root
   ``streamlit_app.py`` entrypoint may, alongside ``frontend`` and ``utils``.
5. Every top-level module of the package has an explicit rule, so a new layer
   cannot appear without a deliberate decision.

How it works
------------
Every ``.py`` file is parsed with :mod:`ast` (nothing is imported or executed).
Absolute and relative ``import`` / ``from ... import`` statements are resolved
to absolute module names, mapped to their layer, and compared against the
rules. The analyser itself is unit-tested below against synthetic source so a
regression in the checker cannot make the boundary tests pass vacuously.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

# =============================================================================
# Rules
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_NAME = "marathon_coach"
PACKAGE_ROOT = PROJECT_ROOT / "src" / PACKAGE_NAME
ENTRYPOINT_FILE = PROJECT_ROOT / "streamlit_app.py"

ALLOWED_LAYER_DEPENDENCIES: dict[str, frozenset[str]] = {
    "utils": frozenset(),
    "backend": frozenset({"utils"}),
    "frontend": frozenset({"utils"}),
    "evals": frozenset({"utils", "backend"}),
    "launcher": frozenset({"utils", "backend", "frontend"}),
}

ENTRYPOINT_ALLOWED_LAYERS = frozenset({"launcher", "frontend", "utils"})

# The package's own ``__init__.py`` is treated as a pseudo-layer that may not
# import any layer (it only exposes the package version).
ROOT_PSEUDO_LAYER = "<package root>"


# =============================================================================
# Import analysis
# =============================================================================


@dataclass(frozen=True)
class ImportedModule:
    """An absolute module name referenced by an import statement."""

    module_name: str
    line_number: int


@dataclass(frozen=True)
class BoundaryViolation:
    """A single import that breaks the layer rules."""

    source_file: Path
    line_number: int
    importing_layer: str
    imported_layer: str

    def describe(self) -> str:
        relative_path = self.source_file.relative_to(PROJECT_ROOT)
        return (
            f"{relative_path}:{self.line_number}: layer '{self.importing_layer}' "
            f"must not import layer '{self.imported_layer}'"
        )


def layer_of_module(module_name: str) -> str | None:
    """Return the layer a module belongs to, or ``None`` if it is outside the package."""
    parts = module_name.split(".")
    if parts[0] != PACKAGE_NAME or len(parts) < 2:
        return None
    return parts[1]


def module_name_for_file(file_path: Path) -> tuple[str, bool]:
    """Return ``(absolute module name, is_package)`` for a file inside ``src/``."""
    relative_parts = list(file_path.relative_to(PACKAGE_ROOT.parent).with_suffix("").parts)
    is_package = relative_parts[-1] == "__init__"
    if is_package:
        relative_parts.pop()
    return ".".join(relative_parts), is_package


def resolve_import_from(node: ast.ImportFrom, current_module: str, is_package: bool) -> list[str]:
    """Resolve a (possibly relative) ``from ... import ...`` to absolute module names."""
    if node.level == 0:
        base_module = node.module or ""
    else:
        package_parts = current_module.split(".")
        if not is_package:
            package_parts = package_parts[:-1]
        levels_up = node.level - 1
        if levels_up:
            package_parts = package_parts[:-levels_up]
        if node.module:
            package_parts.append(node.module)
        base_module = ".".join(package_parts)

    # ``from marathon_coach import backend`` names the layer in the alias list.
    if base_module == PACKAGE_NAME:
        return [f"{PACKAGE_NAME}.{alias.name}" for alias in node.names]
    return [base_module]


def imported_modules(
    source: str, current_module: str, is_package: bool
) -> Iterator[ImportedModule]:
    """Yield every absolute module name imported by ``source``."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield ImportedModule(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            for module_name in resolve_import_from(node, current_module, is_package):
                yield ImportedModule(module_name, node.lineno)


def find_violations(
    source: str,
    source_file: Path,
    current_module: str,
    is_package: bool,
    importing_layer: str,
    allowed_layers: frozenset[str],
) -> list[BoundaryViolation]:
    """Return every import in ``source`` that targets a layer outside ``allowed_layers``."""
    violations: list[BoundaryViolation] = []
    for imported in imported_modules(source, current_module, is_package):
        imported_layer = layer_of_module(imported.module_name)
        if imported_layer is None or imported_layer == importing_layer:
            continue
        if imported_layer not in allowed_layers:
            violations.append(
                BoundaryViolation(
                    source_file=source_file,
                    line_number=imported.line_number,
                    importing_layer=importing_layer,
                    imported_layer=imported_layer,
                )
            )
    return violations


def package_python_files() -> list[Path]:
    """Every Python file inside the package, sorted for stable output."""
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def top_level_module_names() -> set[str]:
    """Names of the package's top-level sub-packages and modules."""
    names: set[str] = set()
    for child in PACKAGE_ROOT.iterdir():
        if child.is_dir() and (child / "__init__.py").exists():
            names.add(child.name)
        elif child.suffix == ".py" and child.stem != "__init__":
            names.add(child.stem)
    return names


# =============================================================================
# Boundary tests on the real code base
# =============================================================================


def test_every_top_level_module_has_an_explicit_rule() -> None:
    unruled = top_level_module_names() - ALLOWED_LAYER_DEPENDENCIES.keys()
    assert not unruled, (
        f"Top-level modules without a layer rule: {sorted(unruled)}. "
        "Add them to ALLOWED_LAYER_DEPENDENCIES and docs/architecture.md."
    )


def test_package_layers_respect_import_rules() -> None:
    violations: list[BoundaryViolation] = []

    for file_path in package_python_files():
        current_module, is_package = module_name_for_file(file_path)
        layer = layer_of_module(current_module)

        if layer is None:
            importing_layer, allowed_layers = ROOT_PSEUDO_LAYER, frozenset[str]()
        else:
            importing_layer, allowed_layers = layer, ALLOWED_LAYER_DEPENDENCIES[layer]

        violations.extend(
            find_violations(
                source=file_path.read_text(encoding="utf-8"),
                source_file=file_path,
                current_module=current_module,
                is_package=is_package,
                importing_layer=importing_layer,
                allowed_layers=allowed_layers,
            )
        )

    assert not violations, "\n".join(violation.describe() for violation in violations)


def test_entrypoint_imports_only_launcher_frontend_and_utils() -> None:
    if not ENTRYPOINT_FILE.exists():
        pytest.skip("streamlit_app.py is created on Day 6 of the refactor plan")

    violations = find_violations(
        source=ENTRYPOINT_FILE.read_text(encoding="utf-8"),
        source_file=ENTRYPOINT_FILE,
        current_module="streamlit_app",
        is_package=False,
        importing_layer="<entrypoint>",
        allowed_layers=ENTRYPOINT_ALLOWED_LAYERS,
    )
    assert not violations, "\n".join(violation.describe() for violation in violations)


# =============================================================================
# Self-tests of the analyser (guard against vacuous passes)
# =============================================================================


def _violations_for(source: str, current_module: str, is_package: bool = False) -> list[str]:
    layer = layer_of_module(current_module)
    assert layer is not None
    violations = find_violations(
        source=source,
        source_file=PROJECT_ROOT / "synthetic.py",
        current_module=current_module,
        is_package=is_package,
        importing_layer=layer,
        allowed_layers=ALLOWED_LAYER_DEPENDENCIES[layer],
    )
    return [violation.imported_layer for violation in violations]


@pytest.mark.parametrize(
    ("source", "current_module", "expected_layers"),
    [
        ("import marathon_coach.backend.api", "marathon_coach.utils.text", ["backend"]),
        (
            "from marathon_coach.frontend import app",
            "marathon_coach.backend.container",
            ["frontend"],
        ),
        ("from marathon_coach import evals", "marathon_coach.backend.container", ["evals"]),
        ("from ...backend import settings", "marathon_coach.utils.schemas.chat", ["backend"]),
        ("from ..launcher import start", "marathon_coach.frontend.app", ["launcher"]),
        ("from marathon_coach.utils import text", "marathon_coach.backend.container", []),
        ("from marathon_coach.backend import container", "marathon_coach.evals.cli", []),
        ("from . import chat", "marathon_coach.utils.schemas.base", []),
        ("import json\nimport httpx", "marathon_coach.utils.text", []),
    ],
)
def test_analyser_detects_cross_layer_imports(
    source: str, current_module: str, expected_layers: list[str]
) -> None:
    assert _violations_for(source, current_module) == expected_layers


def test_analyser_resolves_relative_imports_from_package_init() -> None:
    # Inside ``marathon_coach/utils/schemas/__init__.py`` one dot is the
    # ``schemas`` package itself, so three dots are needed to reach the root.
    assert _violations_for(
        "from ...backend import api", "marathon_coach.utils.schemas", is_package=True
    ) == ["backend"]
    assert _violations_for("from .. import text", "marathon_coach.utils.schemas", True) == []
