# Contributing to ATGraph

Thank you for looking into the code. This page is the short version; the documentation has a
"Contributing" section with the full guides ("Adding a step", "Adding a deeper level").

## The rule that comes first

**A change must not change a result unless that is its stated purpose.** The repository stores
fingerprints of the outputs of the 36-zone example, simulated and at every expectation level
(`tests/e2e/arc36_fingerprints.json`). The end-to-end tests compare every run against them, so a change that
moves a single choice, or a single bit of an expected trip table, turns the tests red. If a result is meant to
change, update the fingerprints in a commit of their own and say why in its message.

## Setting up

```
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements/py311.txt
pip install -e . --group dev
pre-commit install
```

The verified environments are pinned in `requirements/`. Results are checked bit for bit in those
environments; other versions of the numerical libraries may round differently. `--group dev` (pip 25.1 or
later) installs the development tools at the versions the continuous integration uses, and `pre-commit install`
runs the quick checks at each commit.

## Before you open a pull request

```
tools/ci.sh
```

runs what the continuous integration runs: the hygiene check, the linter and the formatter check,
the commit hooks on every file, the unit tests, a build of the wheel, and the contract and end-to-end
tests against the installed wheel from another directory.

## Conventions

- **English, plain ASCII.** Code, comments, documentation and commit messages.
- **No data.** Model inputs and outputs never enter the repository. Tests download the public
  example or build small tables in code.
- **No machine-specific paths, names or addresses** anywhere, including examples and tests.
- **Every comparison comes with a control that must fail.** A referee that cannot fail proves
  nothing; see `src/atgraph/verification/`.
- **Docstrings say what the code does and which ActivitySim behaviour it reproduces**, by naming
  the ActivitySim function. They do not tell the history of the code.
- Formatting and linting are done by `ruff` with the settings in `pyproject.toml`.

## Commit messages

One line that says what changed, a blank line, then why. Plain ASCII.
