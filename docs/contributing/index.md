# Contributing

## The rule that comes first

**A change must not change a result unless that is its stated purpose.**

The end-to-end tests hold the SHA-256 of every output file of the 36-zone example, simulated and at every
expectation level (`tests/e2e/arc36_fingerprints.json`). A change that moves one choice, or one bit of one
expected matrix cell, turns them red. When a result is meant to change, the fingerprints are updated in a commit
of their own whose message says what changed and why (`tools/make_fingerprints.py`).

## Development setup

```text
$ python3.11 -m venv .venv && . .venv/bin/activate
$ pip install -r requirements/py311.txt
$ pip install -e . --group dev
$ pre-commit install
$ atgraph doctor
```

`requirements/py311.txt` pins the verified environment (`py310.txt` for Python 3.10; the continuous integration
runs both). `atgraph doctor` must end with "a verified environment";
otherwise the fingerprint tests are skipped, because another version of a numerical library may round differently.
In the fresh environment of `tools/ci.sh` they are never skipped: there a skip is a failure.

`--group dev` (pip 25.1 or later) installs the development tools at the versions the continuous integration uses.
`pre-commit install` runs the quick checks at each commit.

`pytest` runs the tests with the numerical settings of a run: one thread per process, the same CPU instructions
on every processor, a fixed hash seed. The test configuration loads `atgraph.testing`, which restarts pytest once
with them. Some tests compute in the test process and compare bits with a run, and without the settings they
would differ on a processor with AVX-512. Start pytest from the command line; under an editor's own test runner
those tests are skipped and say why.

To compare with ActivitySim, install it into the same environment: `pip install -e '.[verify]'`.

## The checks

```text
$ tools/ci.sh quick     # hygiene, lint, format, commit hooks, unit tests: a minute
$ tools/ci.sh           # and: build the wheel, install it into a fresh environment,
                        #      run the contract and end-to-end tests from another directory
```

| Tests | What they hold | Time |
|---|---|---|
| `tests/unit` | the pieces: comparison rules, records, the import wall, the hygiene check | seconds |
| `tests/contract` | the public interface: commands, arguments, exit statuses, file formats | seconds |
| `tests/e2e` | the 36-zone example end to end: fingerprints, a household explained, every chooser of a shard | minutes |
| `atgraph verify` | everything on [the validation page](../validation/index.md) | {{ arc36_verify_time }} on arc-36, with ActivitySim's run |

The end-to-end runs of `stage5` and `stage6` take far longer than those of the other levels. They are made when
`ATGRAPH_E2E_WORLDS=1` is set, as a release's checks set it, and skipped otherwise; set it before a change to the
expectation code is merged.

Run `atgraph verify` on arc-36, with `--activitysim`, before a change to the engine or to the expectation code is
merged. The larger examples are for releases.

## Conventions

- **English, plain ASCII**, in code, comments, documentation and commit messages. `tools/check_hygiene.py`
  enforces it, together with: no absolute path of a particular machine, no e-mail address, no data file, no
  notebook with stored outputs, no large binary.
- **No model data in the repository.** Tests fetch the public example or build small tables in code.
- **Formatting and lint**: `ruff format` and `ruff check`, configured in `pyproject.toml`.
- **A docstring says what the code does and what it promises**, in the present tense. How the code came to be
  belongs in the commit message.
- **Refuse, do not guess.** Code that meets a setting or a structure it does not handle raises an error that
  names it. `NotImplementedError` is for "ATGraph does not have this yet"; a configuration error is for a model
  that is inconsistent.
- **Numbers in the documentation** come from `docs/numbers.json`. A page names the entry between double braces
  and the build fills in its text; the README carries the text between two markers. `tools/check_numbers.py`
  checks both.

## Where things are

Start with [](../how-it-works/architecture.md). The two guides in this section walk through the two changes that
are most likely: [](adding-a-step.md) and [](adding-a-level.md).

```{toctree}
:maxdepth: 1
:hidden:

adding-a-step
adding-a-level
releasing
```
