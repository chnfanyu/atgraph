# ATGraph

ATGraph runs an ActivitySim model with every choice step as an explicit probability model: simulate
it, or switch on an expectation level and get expected trip tables in one run.

> **Status: pre-release.** The command line and the file formats may still change.

## What it does

- **Runs your configuration as it is.** The same configuration directories, the same input tables and
  skims, the same output tables and trip matrices, under the same file names.
- **Expectation levels.** One switch, `--expect`, turns the last steps of the model from draws into
  probabilities: the steps before the boundary are simulated once, the steps behind it are integrated,
  and the trip matrices hold expected trips.
- **Explain a household.** For any household of a run: every choice it made, with the alternatives,
  their probabilities and the random number that was drawn.
- **Verify it yourself.** One command reruns the checks and prints PASS or FAIL, each comparison with a
  control that must fail.

## Documentation

The documentation is in `docs/`. Start with `docs/getting-started/quickstart.md`.

## License

BSD 3-Clause; see `LICENSE`. Parts of ATGraph follow ActivitySim's source; see
`THIRD_PARTY_NOTICES.md`.
