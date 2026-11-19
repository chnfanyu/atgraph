# ATGraph

ATGraph runs an ActivitySim model with every choice step as an explicit probability model: simulate it, or switch
on an expectation level and get expected trip tables in one run.

```text
$ atgraph example fetch arc-36 arc36
$ atgraph run -c arc36/overlay -c arc36/configs -d arc36/data -o out
$ atgraph explain out --household 45921
$ atgraph verify -c arc36/overlay -c arc36/configs -d arc36/data -w work
```

It takes the configuration directories, input tables and skims of an ActivitySim model as they are, and writes the
tables and trip matrices that ActivitySim writes, under the same names.

Expectation levels
: One switch, `--expect`. The steps in front of the level's boundary are simulated once; the steps behind it are
  computed as probabilities instead of drawn, and the trip matrices hold expected trips. See
  [](user-guide/expectation-levels.md).

Explain a household
: For any household of a finished run: every choice it made, with the alternatives, their probabilities, the random
  number drawn and the alternative it selects. See [](user-guide/explaining.md).

Verify it yourself
: One command reruns the comparisons on your machine and prints PASS or FAIL. Every comparison is also given a
  planted difference that it must report. See [](user-guide/verifying.md) and [](validation/index.md).

```{toctree}
:maxdepth: 2
:hidden:

getting-started/index
user-guide/index
how-it-works/index
validation/index
contributing/index
reference/index
```
