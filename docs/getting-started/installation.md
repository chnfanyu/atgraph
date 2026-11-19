# Installation

ATGraph runs on Linux x86-64 (including WSL2 on Windows) with Python 3.10.

```text
$ python3.10 -m venv atgraph-env && . atgraph-env/bin/activate
$ pip install -r requirements/py310.txt
$ pip install --no-deps atgraph
$ atgraph doctor
```

`requirements/py310.txt` pins the versions of the numerical libraries the results were verified with. `atgraph
doctor` reports the environment and ends with "a verified environment" when it is one of them.

A plain `pip install atgraph` works too and takes the newest patch versions of the same libraries. Runs work in
such an environment; in rare cases a choice can differ from a verified environment's, where a random number lies
within floating-point rounding of a decision boundary. `atgraph doctor` says which case you are in.

## To compare with ActivitySim

```text
$ pip install 'atgraph[verify]'
```

installs ActivitySim 1.5.1 beside ATGraph, for `atgraph verify --activitysim`. ATGraph itself never imports it.

## What ATGraph sets for you

Before any numerical library is loaded, the command line sets one thread per process, switches the AVX-512 code
paths of the libraries off and fixes the hash seed. These settings decide the last bit of some floating-point
results, so they are part of what "the same result on another machine" means. They are recorded in every run
manifest.
