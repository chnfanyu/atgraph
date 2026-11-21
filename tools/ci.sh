#!/usr/bin/env bash
# What the continuous integration runs.  From any directory:
#
#     tools/ci.sh           everything
#     tools/ci.sh quick     the checks that need no example data: hygiene, the files written from the source,
#                           lint, format, the commit hooks, unit tests
#
# PYTHON names the interpreter (default: python); the development tools are those of `pip install --group dev`.
# The end-to-end part builds the wheel, installs it into a fresh environment with the pinned requirements of this
# Python version, and runs the contract and end-to-end tests from another directory, so nothing is imported from
# the source tree.  The commit hooks run when pre-commit is installed, and the documentation is built with
# warnings as errors when Sphinx is installed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

echo "== hygiene"
"$PY" tools/check_hygiene.py --self-test
"$PY" tools/check_hygiene.py

echo "== files written from the source, and the numbers"
"$PY" tools/make_compatibility.py --check
"$PY" tools/make_cli_reference.py --check
"$PY" tools/make_front_page.py --check
"$PY" tools/make_policy_figure.py --check
"$PY" tools/make_notices.py --check
"$PY" tools/check_numbers.py

echo "== lint and format"
"$PY" -m ruff check .
"$PY" -m ruff format --check .

if "$PY" -m pre_commit --version > /dev/null 2>&1; then
  echo "== commit hooks on every file"
  "$PY" -m pre_commit run --all-files --show-diff-on-failure
else
  echo "== commit hooks: skipped (pre-commit is not installed)"
fi

echo "== unit tests"
"$PY" -m pytest tests/unit -q

if [ "${1:-}" = quick ]; then
  exit 0
fi

echo "== wheel"
rm -rf dist
"$PY" -m build --wheel --outdir dist . > /dev/null
WHEEL=$(ls dist/atgraph-*.whl)

echo "== contract and end-to-end tests on the installed wheel, from another directory"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
VERSION=$("$PY" -c 'import sys; print(f"py{sys.version_info[0]}{sys.version_info[1]}")')
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install --quiet --upgrade pip
"$WORK/venv/bin/python" -m pip install --quiet -r "requirements/$VERSION.txt"
"$WORK/venv/bin/python" -m pip install --quiet --no-deps "$WHEEL"
"$WORK/venv/bin/python" -m pip install --quiet --group test
cp -r tests "$WORK/tests"
cp pyproject.toml "$WORK/pyproject.toml"
mkdir "$WORK/docs" && cp docs/front_page.json "$WORK/docs/"  # the front page's choice, checked against the software
# The fresh environment is a verified one: there the fingerprint tests must run, not be skipped.
( cd "$WORK" && ATGRAPH_REQUIRE_VERIFIED=1 venv/bin/python -m pytest tests/contract tests/e2e -q )
if "$PY" -c 'import sphinx, myst_parser, pydata_sphinx_theme' 2> /dev/null; then
  echo "== documentation"
  "$PY" -m sphinx -W --keep-going -q -b html docs "$WORK/docs"
else
  echo "== documentation: skipped (Sphinx is not installed)"
fi
echo "== all passed"
