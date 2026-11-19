"""Worker processes: results, a task's exception, and a worker that ends without its result."""

import os
import signal
import time

import pytest

from atgraph.engine.run import workers as W

_STATE = {}


def _remember(value):
    _STATE["loaded"] = value


def _square(task):
    return task * task


def _loaded(task):
    return (_STATE.get("loaded"), os.getpid())


def _fail_on_three(task):
    if task == 3:
        raise ValueError("three is refused")
    return task


def _fail_or_sleep(task):
    if task == 3:
        time.sleep(0.2)
        raise ValueError("three is refused")
    time.sleep(60)


def _killed_on_three(task):
    if task == 3:
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(0.05)
    return task


def _exit_on_three(task):
    if task == 3:
        os._exit(7)
    return task


def _large(task):
    return bytes(task)


def _unsendable(task):
    return lambda: task


class _Awkward(Exception):
    def __init__(self, first, second):
        super().__init__(f"{first} and {second}")


def _awkward(task):
    raise _Awkward("one", "two")


def _processor(task):
    return sorted(os.sched_getaffinity(0))


@pytest.mark.parametrize("fresh", [False, True])
def test_every_task_has_its_result(fresh):
    with W.Workers(3, fresh=fresh) as pool:
        assert sorted(pool.each(_square, range(20))) == [n * n for n in range(20)]
        assert list(pool.each(_square, [])) == []
        assert sorted(pool.each(_square, [5])) == [25]


def test_the_initializer_runs_once_in_every_process_and_its_work_stays():
    with W.Workers(2, _remember, ("skims",)) as pool:
        seen = list(pool.each(_loaded, range(8)))
    assert {value for value, _ in seen} == {"skims"}
    assert 1 <= len({pid for _, pid in seen}) <= 2
    assert os.getpid() not in {pid for _, pid in seen}


def test_a_fresh_process_for_every_task():
    with W.Workers(2, fresh=True) as pool:
        seen = list(pool.each(_loaded, range(6)))
    assert len({pid for _, pid in seen}) == 6


@pytest.mark.parametrize("fresh", [False, True])
def test_a_tasks_exception_is_raised_with_the_workers_traceback(fresh):
    with pytest.raises(ValueError, match="three is refused") as caught:
        with W.Workers(2, fresh=fresh) as pool:
            list(pool.each(_fail_on_three, range(6)))
    assert isinstance(caught.value.__cause__, W.RemoteTraceback)
    assert "_fail_on_three" in str(caught.value.__cause__)


@pytest.mark.parametrize("fresh", [False, True])
def test_a_killed_worker_ends_the_run_with_its_reason(fresh):
    started = time.time()
    with pytest.raises(W.WorkerLost, match="signal 9 .*memory runs out.* before its task was finished"):
        with W.Workers(2, fresh=fresh) as pool:
            list(pool.each(_killed_on_three, range(40)))
    assert time.time() - started < 30


def test_a_worker_that_exits_is_named_by_its_status():
    with pytest.raises(W.WorkerLost, match="ended with exit status 7"):
        with W.Workers(2) as pool:
            list(pool.each(_exit_on_three, range(6)))


def test_large_results_and_results_that_cannot_be_sent():
    with W.Workers(2) as pool:
        sizes = sorted(len(result) for result in pool.each(_large, [0, 1, 3_000_000, 9_000_000]))
        assert sizes == [0, 1, 3_000_000, 9_000_000]
        with pytest.raises(Exception, match="pickle|lambda"):
            list(pool.each(_unsendable, [1]))


def test_an_exception_ends_every_process_at_once():
    pool = W.Workers(3)
    processes = [process for process, _ in pool._all]
    started = time.time()
    with pytest.raises(ValueError):
        list(pool.each(_fail_or_sleep, [0, 0, 3]))
    assert time.time() - started < 30
    assert not any(process.is_alive() for process in processes)
    with pytest.raises(RuntimeError, match="have ended"):
        list(pool.each(_square, [1]))


def test_results_not_taken_end_the_processes():
    pool = W.Workers(2)
    processes = [process for process, _ in pool._all]
    results = pool.each(_square, range(10))
    next(results)
    results.close()
    assert not any(process.is_alive() for process in processes)


def test_an_exception_that_cannot_be_rebuilt_arrives_as_its_message():
    with pytest.raises(RuntimeError, match="_Awkward: one and two"):
        with W.Workers(1) as pool:
            list(pool.each(_awkward, [1]))


def test_processes_stay_on_the_processors_named():
    allowed = sorted(os.sched_getaffinity(0))
    with W.Workers(2, cpus=allowed[:1]) as pool:
        assert list(pool.each(_processor, range(4))) == [allowed[:1]] * 4


def test_how_a_process_ended_in_words():
    assert W.ended(None) == "stopped answering"
    assert W.ended(1) == "ended with exit status 1"
    assert W.ended(-15) == "was ended by signal 15 (SIGTERM)"
    assert W.ended(-9).startswith("was ended by signal 9 (SIGKILL), which is what the system does")
