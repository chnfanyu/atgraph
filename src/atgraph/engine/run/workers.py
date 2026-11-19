"""Worker processes: tasks run in forked processes, and a process that ends without its result ends the run.

A worker can be ended from outside.  When a machine runs out of memory, the system ends the process that holds the
most, and that is usually a worker in the middle of a task.  ``multiprocessing.Pool`` replaces such a worker and then
waits for ever for the result of the task it had.  Here every worker has a pipe of its own to the process that
started it; when the worker ends, the pipe closes, and :class:`WorkerLost` says how the worker ended.

Two arrangements:

* ``Workers(count, initializer, initargs)``: ``count`` processes started at once, each of which runs
  ``initializer(*initargs)`` and then one task after another.  What the initializer loaded stays loaded.
* ``Workers(count, fresh=True)``: every task has a process of its own, started with the task and ended with it, and at
  most ``count`` of them at a time.  Whatever memory a task took is given back when it ends.

A task's exception is raised in the starting process, with the worker's traceback as its cause, and ends all the
processes, as a lost worker does: after either, the tasks still running have no one to report to.  Results come in the
order the tasks end.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import signal
import traceback
from multiprocessing.connection import wait


class WorkerLost(RuntimeError):
    """A worker process ended without returning the result of its task."""


class RemoteTraceback(Exception):
    """The traceback of an exception raised in a worker, as the worker formatted it."""

    def __init__(self, text):
        super().__init__(text)
        self.text = text

    def __str__(self):
        return self.text


def _portable(error):
    """``error`` if it survives the pipe, a RuntimeError with its type and message otherwise."""
    try:
        pickle.loads(pickle.dumps(error))
        return error
    except Exception:
        return RuntimeError(f"{type(error).__name__}: {error}")


def _serve(connection, inherited, index, cpus, initializer, initargs):
    """The life of one worker: the tasks that arrive on ``connection``, one after another, until it closes."""
    for other in inherited:  # this process's copies of the other workers' pipes
        other.close()
    if cpus:
        os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    try:
        if initializer is not None:
            initializer(*initargs)
        while True:
            try:
                function, task = connection.recv()
            except EOFError:  # the starting process closed the pipe: no more tasks
                return
            try:
                answer = pickle.dumps((True, function(task)), protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as error:
                answer = pickle.dumps((False, _portable(error), traceback.format_exc()))
            connection.send_bytes(answer)
    except KeyboardInterrupt:  # the starting process gets the same signal and reports it
        return


def ended(exitcode):
    """How a process with ``exitcode`` ended, in words."""
    if exitcode is None:
        return "stopped answering"
    if exitcode >= 0:
        return f"ended with exit status {exitcode}"
    try:
        name = signal.Signals(-exitcode).name
    except ValueError:
        name = "an unnamed signal"
    how = f"was ended by signal {-exitcode} ({name})"
    if -exitcode == signal.SIGKILL:
        how += ", which is what the system does to the process that holds the most memory when memory runs out"
    return how


class Workers:
    """Processes that run tasks (see the module's description).

    ``cpus``: the k-th process started stays on the k-th of these processors (in turn when there are fewer).
    """

    def __init__(self, count, initializer=None, initargs=(), cpus=None, fresh=False):
        self._context = mp.get_context("fork")
        self._count = max(1, int(count))
        self._setup = (list(cpus or []), initializer, tuple(initargs))
        self._fresh = bool(fresh)
        self._started = 0
        self._all, self._idle = [], []
        self._closed = False
        if not self._fresh:
            for _ in range(self._count):
                self._idle.append(self._start())

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        self.close(at_once=kind is not None)

    def _start(self):
        ours, theirs = self._context.Pipe()
        inherited = [connection for _, connection in self._all] + [ours]
        process = self._context.Process(
            target=_serve, args=(theirs, inherited, self._started, *self._setup), daemon=True
        )
        process.start()
        theirs.close()
        self._started += 1
        worker = (process, ours)
        self._all.append(worker)
        return worker

    def _retire(self, worker, at_once=False):
        process, connection = worker
        connection.close()
        if at_once and process.is_alive():
            process.terminate()
        process.join(None if at_once else 10)
        if process.is_alive():  # still in a task, or its pipe is held open elsewhere
            process.terminate()
            process.join()
        if worker in self._all:
            self._all.remove(worker)

    def _lost(self, worker):
        process = worker[0]
        process.join(10)
        return WorkerLost(f"a worker process {ended(process.exitcode)} before its task was finished")

    def each(self, function, tasks):
        """``function(task)`` of every task, in the order the tasks end."""
        if self._closed:
            raise RuntimeError("these worker processes have ended")
        waiting = list(tasks)[::-1]
        busy = {}
        try:
            while waiting or busy:
                while waiting and (self._idle or (self._fresh and len(busy) < self._count)):
                    worker = self._idle.pop() if self._idle else self._start()
                    try:
                        worker[1].send((function, waiting.pop()))
                    except OSError:
                        raise self._lost(worker) from None
                    busy[worker[1]] = worker
                for connection in wait(list(busy)):
                    worker = busy.pop(connection)
                    try:
                        answer = pickle.loads(connection.recv_bytes())
                    except (EOFError, OSError):
                        raise self._lost(worker) from None
                    if self._fresh:
                        self._retire(worker)
                    else:
                        self._idle.append(worker)
                    if not answer[0]:
                        raise answer[1] from RemoteTraceback(answer[2])
                    yield answer[1]
        except BaseException:  # also when the caller stops taking results
            self.close(at_once=True)
            raise

    def close(self, at_once=False):
        """End the processes: at the end of their task loop, or ``at_once`` whatever they are doing."""
        self._closed = True
        for worker in list(self._all):
            worker[1].close()
        for worker in list(self._all):
            self._retire(worker, at_once=at_once)
        self._all, self._idle = [], []
