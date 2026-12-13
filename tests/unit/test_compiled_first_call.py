"""A compiled kernel's first call in a process (``atgraph.engine.compiled.rows.Once``): made holding the kernel's
lock, so that the processes of a run that reach a kernel together compile it once; later calls take no lock; other
argument types are a first call again; without file locks the call is still made.  Kernels called one after the
other (``in_order``) are compiled ahead by the process that finds them free, and waited for where another process
is at them.  A generated source is written once."""

import contextlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from atgraph.engine.compiled import rows as R

SOURCE = """import numpy as np
import numba as nb


@nb.njit(cache=True)
def total(x):
    s = 0.0
    for i in range(x.shape[0]):
        s += x[i]
    return s
"""

TWO = """import numba as nb


@nb.njit(cache=True)
def add_one(u):
    for i in range(u.shape[0]):
        u[i] += 1.0


@nb.njit(cache=True)
def double(u):
    for i in range(u.shape[0]):
        u[i] *= 2.0
"""

HOLDER = """
import fcntl, sys, time
handle = open(sys.argv[1], "a")
fcntl.flock(handle, fcntl.LOCK_EX)
open(sys.argv[2], "w").close()
time.sleep(float(sys.argv[3]))
"""


@pytest.fixture(autouse=True)
def kernels_in_the_test_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "CACHE", tmp_path / "compiled")
    monkeypatch.setattr(R, "_KERNELS", {})
    monkeypatch.setattr(R, "FIRST_CALLS", [])


@pytest.fixture
def counted(monkeypatch):
    """The lock replaced by a counter of the times it is taken."""
    taken = []

    @contextlib.contextmanager
    def exclusive(path, wait=True):
        taken.append(path)
        yield True

    monkeypatch.setattr(R, "_exclusive", exclusive)
    return taken


def _held(lock, held, seconds):
    """A process that holds ``lock`` for ``seconds``, started and holding it."""
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(lock), str(held), str(seconds)])
    deadline = time.time() + 20
    while not held.exists():
        assert time.time() < deadline and holder.poll() is None, "the holder never took the lock"
        time.sleep(0.02)
    return holder


def test_a_kernel_is_one_per_process_with_its_lock_beside_its_source():
    k = R.kernel(SOURCE, "total")
    assert R.kernel(SOURCE, "total") is k
    assert isinstance(k, R.Once)
    source = Path(sys.modules[k.function.py_func.__module__].__file__)
    assert source.parent == R.CACHE and source.read_text() == SOURCE
    assert k.lock == source.with_suffix(".total.lock")  # a lock of its own: other kernels of the source stay free
    assert k(np.arange(5.0)) == 10.0
    assert [(c[0], c[1]) for c in R.FIRST_CALLS] == [(source.stem, "total")]


def test_only_the_first_call_with_given_argument_types_takes_the_lock(counted):
    calls = []
    once = R.Once(lambda *a: calls.append(a) or len(calls), R.CACHE / "k.lock")
    x = np.arange(6.0)
    assert once(x) == 1 and len(counted) == 1
    assert once(x + 1) == 2 and once(x) == 3 and len(counted) == 1  # the same types: straight to the function
    assert once(x.astype(np.float32)) == 4 and len(counted) == 2  # another dtype
    assert once(x[::2]) == 5 and len(counted) == 3  # not contiguous
    assert once(x.reshape(2, 3)) == 6 and len(counted) == 4  # other dimensions
    assert once(x, 3) == 7 and once(x, 4) == 8 and len(counted) == 5  # a scalar by its type
    assert once(x, 3.0) == 9 and len(counted) == 6
    fixed = x.copy()
    fixed.flags.writeable = False
    assert once(fixed) == 10 and len(counted) == 7  # an array that cannot be written: another type to numba
    assert len(R.FIRST_CALLS) == 7


def test_the_first_call_waits_while_another_process_holds_the_lock(tmp_path):
    lock, held = tmp_path / "k.lock", tmp_path / "held"
    holder = _held(lock, held, 1.5)
    try:
        once = R.Once(lambda x: float(x.sum()), lock)
        t0 = time.perf_counter()
        assert once(np.ones(4)) == 4.0
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        assert once(np.ones(4)) == 4.0
        second = time.perf_counter() - t0
    finally:
        holder.wait(timeout=20)
    assert first > 0.5, f"the first call returned after {first:.2f} s although the lock was held"
    assert second < 0.5
    waited, called = R.FIRST_CALLS[0][2:]
    assert waited > 0.5 and called < 0.5


def test_without_file_locks_the_first_call_is_made_all_the_same(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "fcntl", None)
    once = R.Once(lambda x: float(x.sum()), tmp_path / "k.lock")
    assert once(np.ones(3)) == 3.0 and once(np.ones(3)) == 3.0
    assert not (tmp_path / "k.lock").exists()


def test_a_lock_that_cannot_be_taken_does_not_stop_the_call(tmp_path):
    once = R.Once(lambda x: float(x.sum()), tmp_path / "no_such_directory" / "k.lock")
    assert once(np.ones(3)) == 3.0


def test_an_error_in_the_first_call_releases_the_lock_and_is_not_a_seen_call(tmp_path):
    def fails(x):
        raise ValueError("no")

    once = R.Once(fails, tmp_path / "k.lock")
    for _ in range(2):  # the second attempt would hang on a lock still held
        with pytest.raises(ValueError):
            once(np.ones(2))
    assert not once.seen and not R.FIRST_CALLS


def test_compiling_ahead_makes_no_call_and_the_call_after_it_takes_no_lock():
    k = R.kernel(SOURCE + "# ahead\n", "total")
    x = np.arange(4.0)
    k.ahead((x,), R._types((x,)))
    assert len(k.function.signatures) == 1 and len(k.seen) == 1 and len(R.FIRST_CALLS) == 1
    assert k(x) == 6.0
    assert len(k.function.signatures) == 1 and len(R.FIRST_CALLS) == 1


def test_compiling_ahead_leaves_a_kernel_another_process_is_at(tmp_path):
    k = R.kernel(SOURCE + "# busy\n", "total")
    x = np.arange(4.0)
    holder = _held(k.lock, tmp_path / "held", 1.5)
    try:
        t0 = time.perf_counter()
        k.ahead((x,), R._types((x,)))
        assert time.perf_counter() - t0 < 0.5
        assert not k.function.signatures and not k.seen and not R.FIRST_CALLS
    finally:
        holder.wait(timeout=20)
    assert k(x) == 6.0 and len(k.seen) == 1


def test_kernels_in_order_are_compiled_ahead_and_called_in_turn():
    first, second = R.kernel(TWO, "add_one"), R.kernel(TWO, "double")
    u = np.zeros(3)
    R.in_order([(first, (u,)), (second, (u,))])
    assert u.tolist() == [2.0, 2.0, 2.0]  # (0 + 1) * 2
    assert [(c[1], c[2]) for c in R.FIRST_CALLS] == [("add_one", 0.0), ("double", 0.0)]  # ahead: no waiting
    R.in_order([(second, (u,)), (first, (u,))])
    assert u.tolist() == [5.0, 5.0, 5.0] and len(R.FIRST_CALLS) == 2


def test_a_kernel_in_order_waits_at_its_call_for_the_process_that_is_at_it(tmp_path):
    source = TWO + "# waits\n"
    first, second = R.kernel(source, "add_one"), R.kernel(source, "double")
    u = np.zeros(2)
    holder = _held(second.lock, tmp_path / "held", 1.5)
    try:
        t0 = time.perf_counter()
        R.in_order([(first, (u,)), (second, (u,))])
        took = time.perf_counter() - t0
    finally:
        holder.wait(timeout=20)
    assert u.tolist() == [2.0, 2.0]
    ahead, waited = R.FIRST_CALLS
    assert ahead[1] == "add_one" and ahead[2] == 0.0
    assert waited[1] == "double" and waited[2] > 0.3 and took > 0.3


def test_a_source_another_process_wrote_meanwhile_is_left_as_it_is(monkeypatch):
    """Two processes that find no file both mean to write it; the second, once it holds the lock, finds the first's
    file and leaves it (a file written again would have another time stamp, and numba would compile again)."""
    source, written = SOURCE + "# raced\n", []

    @contextlib.contextmanager
    def exclusive(path, wait=True):
        other = path.with_suffix(".py")
        if not other.exists():  # the other process, while this one waited for the lock
            other.write_text(source)
            written.append(other.stat().st_mtime_ns)
            time.sleep(0.02)
        yield True

    monkeypatch.setattr(R, "_exclusive", exclusive)
    mod = R.load(source)
    assert written and Path(mod.__file__).stat().st_mtime_ns == written[0]
    assert not list(Path(mod.__file__).parent.glob("*.tmp"))
