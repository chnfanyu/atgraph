"""The package's import wall and path hygiene.

* Every import in ``atgraph/engine`` is relative, or names the standard library or one of the engine's
  numerical libraries.  The engine never imports the rest of ATGraph.
* Nothing in the package imports ActivitySim, except ``atgraph.verification.reference``, which runs ActivitySim as
  the reference of a comparison in a process of its own and imports it only inside the functions that run
  there.
* No dynamic import from a file path anywhere in the package.
* Importing every module of the package in a clean process loads nothing from outside the standard
  library, the installed packages and the package itself.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import atgraph

PACKAGE = Path(atgraph.__file__).resolve().parent
ENGINE = PACKAGE / "engine"
ENGINE_LIBRARIES = {"numpy", "pandas", "pyarrow", "yaml", "h5py", "openmatrix", "numba"}
REFERENCE_LAUNCHER = PACKAGE / "verification" / "reference.py"


def _files(directory):
    return [p for p in sorted(directory.rglob("*.py")) if "__pycache__" not in p.parts]


def _imports(path):
    """(line, module name, level) of every import statement and every constant dynamic import in a file."""
    found, dynamic = [], []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name, 0) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.lineno, node.module or "", node.level))
        elif isinstance(node, ast.Call):
            function = node.func
            name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
            if name in ("import_module", "__import__"):
                argument = node.args[0] if node.args else None
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    found.append((node.lineno, argument.value, 0))
                elif not (isinstance(argument, ast.JoinedStr) and path.parent.name == "cli"):
                    dynamic.append(node.lineno)
            elif name == "spec_from_file_location":
                dynamic.append(node.lineno)
    return found, dynamic


def test_engine_imports_stay_inside_the_wall():
    bad = []
    for path in _files(ENGINE):
        found, dynamic = _imports(path)
        bad += [f"{path.relative_to(PACKAGE)}:{line}: dynamic import" for line in dynamic]
        for line, name, level in found:
            top = name.split(".", 1)[0]
            if level == 0 and top not in ENGINE_LIBRARIES and top not in sys.stdlib_module_names:
                bad.append(f"{path.relative_to(PACKAGE)}:{line}: imports {name}")
    assert not bad, "\n".join(bad)


def test_nothing_imports_activitysim_and_nothing_is_imported_from_a_path():
    bad = []
    for path in _files(PACKAGE):
        found, dynamic = _imports(path)
        bad += [f"{path.relative_to(PACKAGE)}:{line}: dynamic import" for line in dynamic]
        if path == REFERENCE_LAUNCHER:
            continue
        bad += [
            f"{path.relative_to(PACKAGE)}:{line}: imports {name}"
            for line, name, _ in found
            if name.split(".", 1)[0] == "activitysim"
        ]
    assert not bad, "\n".join(bad)


def test_the_reference_launcher_imports_activitysim_only_when_it_runs():
    tree = ast.parse(REFERENCE_LAUNCHER.read_text())
    at_module_level = [
        alias.name if isinstance(node, ast.Import) else node.module
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ]
    assert not [name for name in at_module_level if (name or "").split(".", 1)[0] == "activitysim"]


def test_a_clean_process_loads_nothing_foreign(tmp_path):
    names = sorted(
        ".".join(("atgraph", *path.relative_to(PACKAGE).with_suffix("").parts))
        .removesuffix(".__init__")
        .removesuffix(".__main__")
        for path in _files(PACKAGE)
        if path.name != "__main__.py"
    )
    code = (
        "import importlib, json, sys\n"
        f"for name in {names!r}:\n"
        "    importlib.import_module(name)\n"
        "print(json.dumps({k: getattr(m, '__file__', None) for k, m in list(sys.modules.items())}))\n"
    )
    environment = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    modules = json.loads(done.stdout.strip().splitlines()[-1])
    libraries = tuple({sysconfig.get_paths()[k] for k in ("stdlib", "platstdlib", "purelib", "platlib")})
    foreign = sorted(
        f"{name}: {file}"
        for name, file in modules.items()
        if file and not file.startswith(libraries) and not file.startswith(str(PACKAGE))
    )
    assert not foreign, "\n".join(foreign)
    assert "activitysim" not in modules
