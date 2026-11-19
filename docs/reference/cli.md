# Command line

The texts on this page are the commands' own help, written into the documentation by
`tools/make_cli_reference.py`.

```{literalinclude} cli-help/atgraph.txt
:language: text
```

Every command sets the numerical environment before it loads a numerical library; see
[](../how-it-works/determinism.md).

## atgraph run

```{literalinclude} cli-help/run.txt
:language: text
```

Exit status: 0 when the run completed; 1 when it could not start or failed, with the reason on the last line.
See [](../user-guide/running.md).

## atgraph verify

```{literalinclude} cli-help/verify.txt
:language: text
```

Exit status: 0 PASS, 1 FAIL, 2 the verification could not be made, 3 a planted difference was not caught.
See [](../user-guide/verifying.md).

## atgraph explain

```{literalinclude} cli-help/explain.txt
:language: text
```

Exit status: 0 when the replay gave the run's own rows; 1 when it did not, or when the household cannot be
explained. See [](../user-guide/explaining.md).

## atgraph example

```{literalinclude} cli-help/example.txt
:language: text
```

```{literalinclude} cli-help/example-fetch.txt
:language: text
```

ATGraph contains no model data. `fetch` assembles an example from the files ActivitySim 1.5.1 publishes and
checks each against its recorded SHA-256.

## atgraph doctor

```{literalinclude} cli-help/doctor.txt
:language: text
```

Exit status: 0 in a verified environment, 1 otherwise.
