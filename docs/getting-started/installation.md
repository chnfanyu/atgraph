# Installation

ATGraph runs on Linux x86-64 (including WSL2 on Windows) with Python 3.11 or 3.10. It is installed from a copy of
its repository; in the repository's directory:

```text
$ python3.11 -m venv atgraph-env && . atgraph-env/bin/activate
$ pip install -r requirements/py311.txt
$ pip install --no-deps .
$ atgraph doctor
```

`requirements/py311.txt` pins the versions of the numerical libraries the results were verified with;
`requirements/py310.txt` has the same versions for Python 3.10. `atgraph doctor` reports the environment and ends
with "a verified environment" when it is one of them.

A plain `pip install .` works too and takes the newest patch versions of the same libraries. Runs work in such
an environment; in rare cases a choice can differ from a verified environment's, where a random number lies
within floating-point rounding of a decision boundary. `atgraph doctor` says which case you are in.

## To compare with ActivitySim

```text
$ pip install -r requirements/py311-activitysim.txt
$ pip install --no-deps .
```

installs ActivitySim 1.5.1 beside ATGraph, for `atgraph verify --activitysim`, in the environment the comparisons on
[the validation page](../validation/index.md) were made in, ActivitySim's own libraries included
(`requirements/py310-activitysim.txt` for Python 3.10). ATGraph itself never imports it; `pip install activitysim==1.5.1`
installs it without the pins.

## What ATGraph sets for you

Before any numerical library is loaded, the command line sets one thread per process, switches the AVX-512 code
paths of the libraries off and fixes the hash seed. These settings decide the last bit of some floating-point
results, so they are part of what "the same result on another machine" means. They are recorded in every run
manifest.
