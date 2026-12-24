"""AST guards for pytest marker contracts used by CI.

CPU CI fast excludes ``integration``; slow selects ``slow and not benchmark``.
``integration`` without ``slow`` is never collected.

Kaggle runs MACE and UPET kernels separately. A ``requires_cuda`` test without
an MLIP marker (``requires_mace`` / ``requires_upet`` / ``requires_uma``) is
selected by **both** kernels and wastes GPU minutes.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parent

_MLIP_MARKERS = frozenset({"requires_mace", "requires_upet", "requires_uma"})


def _pytest_mark_name(node: ast.AST) -> str | None:
    """Return ``X`` from ``pytest.mark.X`` / ``pytest.mark.X(...)``, else None."""
    if isinstance(node, ast.Call):
        node = node.func
    if not isinstance(node, ast.Attribute):
        return None
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if (
        isinstance(cur, ast.Name)
        and cur.id == "pytest"
        and len(parts) >= 2
        and parts[-1] == "mark"
    ):
        return parts[-2]
    return None


def _markers_from_expr(expr: ast.AST) -> set[str]:
    name = _pytest_mark_name(expr)
    if name is not None:
        return {name}
    if isinstance(expr, ast.Call):
        names = _markers_from_expr(expr.func)
        for arg in expr.args:
            names |= _markers_from_expr(arg)
        for kw in expr.keywords:
            if kw.arg == "marks":
                names |= _markers_from_expr(kw.value)
        return names
    if isinstance(expr, (ast.List, ast.Tuple)):
        names = set()
        for elt in expr.elts:
            names |= _markers_from_expr(elt)
        return names
    return set()


def _collect_test_items(path: Path) -> list[tuple[str, set[str]]]:
    """Return ``(label, markers)`` for each test function in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module_marks: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "pytestmark":
                    module_marks |= _markers_from_expr(node.value)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "pytestmark"
            and node.value is not None
        ):
            module_marks |= _markers_from_expr(node.value)

    items: list[tuple[str, set[str]]] = []
    rel = path.relative_to(TESTS_ROOT)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                marks = module_marks.copy()
                for dec in node.decorator_list:
                    marks |= _markers_from_expr(dec)
                items.append((f"{rel}::{node.name}", marks))
        elif isinstance(node, ast.ClassDef):
            class_marks = module_marks.copy()
            for dec in node.decorator_list:
                class_marks |= _markers_from_expr(dec)
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not item.name.startswith("test_"):
                    continue
                marks = class_marks.copy()
                for dec in item.decorator_list:
                    marks |= _markers_from_expr(dec)
                items.append((f"{rel}::{node.name}::{item.name}", marks))
    return items


def test_integration_tests_are_also_marked_slow() -> None:
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        for label, marks in _collect_test_items(path):
            if "integration" in marks and "slow" not in marks:
                offenders.append(label)
    assert not offenders, (
        "integration without slow (never selected by CPU CI):\n"
        + "\n".join(f"  - {o}" for o in offenders)
    )


def test_requires_cuda_tests_pin_an_mlip_suite() -> None:
    """CUDA tests must carry requires_mace / requires_upet / requires_uma.

    Otherwise both Kaggle kernels collect them. Parametrize marks on
    ``pytest.param(..., marks=...)`` are included via AST.
    """
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        for label, marks in _collect_test_items(path):
            if "requires_cuda" in marks and not (marks & _MLIP_MARKERS):
                offenders.append(label)
    assert not offenders, (
        "requires_cuda without an MLIP marker (runs on both Kaggle suites):\n"
        + "\n".join(f"  - {o}" for o in offenders)
    )


def test_tests_do_not_combine_mutually_exclusive_mlip_markers() -> None:
    """MLIP stacks (MACE, UPET, UMA) are mutually exclusive; a test may pin at most one."""
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        for label, marks in _collect_test_items(path):
            mlip_marks = marks & _MLIP_MARKERS
            if len(mlip_marks) > 1:
                offenders.append(f"{label}: {sorted(mlip_marks)}")
    assert not offenders, (
        "test carries >1 mutually-exclusive MLIP marker:\n"
        + "\n".join(f"  - {o}" for o in offenders)
    )


def test_gpu_smoke_tests_require_cuda() -> None:
    """Every ``gpu_smoke`` test must also carry ``requires_cuda``."""
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        for label, marks in _collect_test_items(path):
            if "gpu_smoke" in marks and "requires_cuda" not in marks:
                offenders.append(label)
    assert not offenders, (
        "gpu_smoke without requires_cuda (runs unskipped on CPU):\n"
        + "\n".join(f"  - {o}" for o in offenders)
    )


def test_benchmark_tests_are_also_marked_slow_and_excluded_from_ci() -> None:
    """Every ``benchmark`` test must carry ``slow`` and CPU CI must exclude ``benchmark``."""
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        for label, marks in _collect_test_items(path):
            if "benchmark" in marks and "slow" not in marks:
                offenders.append(label)
    assert not offenders, (
        "benchmark without slow (could leak into fast CPU CI):\n"
        + "\n".join(f"  - {o}" for o in offenders)
    )
    ci_text = (TESTS_ROOT.parent / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert ci_text.count("not benchmark") >= 2, (
        "ci.yml must exclude 'not benchmark' in both fast_marker and slow_marker"
    )


def _module_level_imported_modules(path: Path) -> set[str]:
    """Return modules imported at the top of ``path`` (not inside functions)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            for alias in node.names:
                names.add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
    return names


_MLIP_HELPERS_MODULES = (
    "scgo.calculators.mace_helpers",
    "scgo.calculators.uma_helpers",
    "scgo.calculators.upet_helpers",
)
_MACE_ROOT_PACKAGE = "mace"


def _imports_mace_at_module_level(names: set[str]) -> set[str]:
    """Return imported module names that pull optional MLIP helpers in at import time.

    Matches exact helper modules and any dotted path ending in or rooted at them,
    plus direct ``mace`` / ``mace.*`` imports.
    """
    hits: set[str] = set()
    for name in names:
        is_helpers = any(
            name == mod or name.endswith("." + mod) or name.startswith(mod + ".")
            for mod in _MLIP_HELPERS_MODULES
        )
        is_mace = name == _MACE_ROOT_PACKAGE or name.startswith(
            _MACE_ROOT_PACKAGE + "."
        )
        if is_helpers or is_mace:
            hits.add(name)
    return hits


def test_mace_helpers_not_imported_at_collection_time() -> None:
    """MLIP helper modules must not be imported at test collection time.

    A top-level test import of ``mace_helpers``, ``uma_helpers``, or
    ``upet_helpers`` can break sibling suite collection even when tests are
    marked ``requires_mace`` / ``requires_uma`` / ``requires_upet`` (``pytest -m``
    still imports the module). Direct ``mace`` / ``mace.*`` imports are equally fatal.
    """
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        hits = _imports_mace_at_module_level(_module_level_imported_modules(path))
        if hits:
            offenders.append(f"{path.relative_to(TESTS_ROOT)}: {sorted(hits)}")
    assert not offenders, (
        "module-level import of MLIP helper machinery "
        "(breaks sibling CI suite collection):\n"
        + "\n".join(f"  - {o}" for o in offenders)
    )


_OPTIONAL_MLIP_ROOTS = (
    "mace",
    "fairchem",
    "upet",
    "metatomic_torchsim",
    "metatomic_ase",
)


def _imports_optional_mlip_at_module_level(names: set[str]) -> set[str]:
    """Return direct module-level imports of optional MLIP third-party stacks."""
    hits: set[str] = set()
    for name in names:
        if any(
            name == root or name.startswith(root + ".") for root in _OPTIONAL_MLIP_ROOTS
        ):
            hits.add(name)
    return hits


def test_optional_mlip_packages_not_imported_at_collection_time() -> None:
    """Optional MLIP stacks are mutually exclusive across CI suites.

    Test modules must import ``mace``, ``fairchem``, ``upet``, and
    ``metatomic_torchsim`` lazily inside test bodies (or behind
    ``pytest.importorskip``), never at module load time.
    """
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        hits = _imports_optional_mlip_at_module_level(
            _module_level_imported_modules(path)
        )
        if hits:
            offenders.append(f"{path.relative_to(TESTS_ROOT)}: {sorted(hits)}")
    assert not offenders, (
        "module-level import of optional MLIP package "
        "(breaks sibling CI suite collection):\n"
        + "\n".join(f"  - {o}" for o in offenders)
    )


_BYTECODE_CHECK_ROOTS = ("scgo", "tests", "benchmark", "examples", ".github/scripts")


def test_no_orphan_bytecode() -> None:
    """Tracked Python trees must not retain stale .pyc files after module moves/deletes."""
    repo_root = TESTS_ROOT.parent
    orphans: list[str] = []
    for rel_dir in _BYTECODE_CHECK_ROOTS:
        root = repo_root / rel_dir
        if not root.is_dir():
            continue
        for pyc in root.rglob("*.pyc"):
            if pyc.parent.name != "__pycache__":
                orphans.append(str(pyc.relative_to(repo_root)))
                continue
            module = pyc.name.split(".cpython-", 1)[0]
            if not (pyc.parent.parent / f"{module}.py").is_file():
                orphans.append(str(pyc.relative_to(repo_root)))
    assert not orphans, "orphan bytecode detected:\n" + "\n".join(
        f"  - {p}" for p in sorted(orphans)
    )


def _is_stored_validator_call(node: ast.AST) -> bool:
    """Return True when ``node`` calls ``validate_stored_*`` or ``mod.validate_stored_*``."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id.startswith("validate_stored_")
    if isinstance(func, ast.Attribute):
        return func.attr.startswith("validate_stored_")
    return False


def _try_body_calls_stored_validator(body: list[ast.stmt]) -> bool:
    """Return True if ``body`` calls ``validate_stored_*`` outside nested ``try`` blocks."""
    stack: list[ast.AST] = list(body)
    while stack:
        cur = stack.pop()
        if _is_stored_validator_call(cur):
            return True
        if isinstance(
            cur,
            (
                ast.Try,
                ast.TryStar,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return False


def test_metadata_validation_except_handlers_include_scgo_validation_error() -> None:
    """``except ValueError`` around ``validate_stored_*`` must also catch ``SCGOValidationError``.

    ``SCGOValidationError`` subclasses ``SCGOError`` (not ``ValueError``), so a
    handler catching only ``ValueError`` around stored-metadata validators is
    dead code (F2).
    """
    scgo_root = TESTS_ROOT.parent / "scgo"
    offenders: list[str] = []
    for path in sorted(scgo_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Try, ast.TryStar)):
                continue
            if not _try_body_calls_stored_validator(node.body):
                continue
            for handler in node.handlers:
                if handler.type is None:
                    continue
                caught = {
                    n.id for n in ast.walk(handler.type) if isinstance(n, ast.Name)
                }
                if "ValueError" in caught and "SCGOValidationError" not in caught:
                    offenders.append(f"{path.relative_to(scgo_root)}:{handler.lineno}")
    assert not offenders, (
        "except handler catching ValueError without SCGOValidationError around "
        "validate_stored_*:\n" + "\n".join(f"  - {o}" for o in offenders)
    )
