# Releasing

1. `tools/ci.sh` passes on every verified Python version.
2. `atgraph verify --activitysim` passes on arc-36 and on arc-fulton in every verified environment.
3. The full region is run with every step simulated and at the default level; the outputs equal the previous
   release's unless the release says otherwise.
4. `docs/numbers.json` is updated from those runs, and the documentation builds without a warning.
5. `CHANGELOG.md` says what changed for a user, and whether any result changed.
6. The version in `src/atgraph/_version.py` is set, the commit is tagged, and the wheel is built from the tag.
