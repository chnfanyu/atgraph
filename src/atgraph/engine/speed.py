"""The engine's faster paths, and the one switch that turns them off.

The plain code of a step reads as the model does: every expression of a spec over all choosers, one step after the
other, each world from its start.  Three mechanisms compute the same numbers with less work:

    compile   a spec's rows translated into one loop over the choosers (``atgraph.engine.compiled``)
    batch     many requests of one kind answered in one pass (the expected tables: ``atgraph.expect``)
    share     a result computed once and handed to every place that would compute it again
              (``atgraph.engine.memo``; what a shard's tasks keep for each other)

A function with a faster twin says so where its plain code is::

    def _compiled():
        from ..compiled import tour_mode

        return tour_mode.evaluate


    @speed.faster("compile", _compiled)
    def evaluate(model, merged, tables, skim_dict, ordinal):
        ...the plain code...

While the mechanism is on, a call of ``evaluate`` goes to the twin (``_compiled()`` imports it at the first such
call: the twin's module imports this one); ``evaluate.plain`` is the plain code whatever the switch says -- the
twin's own way back for what it does not cover, and what the tests compare it with.  ``pairs()`` lists every plain
function with its twin.

The switch is ``ATGRAPH_FASTER_PATHS`` in the environment (``atgraph run --plain`` sets it), read when this module
loads:

    on                     every mechanism (the default)
    off                    the plain code alone
    off:compile            that mechanism off, the others on; several: ``off:compile,share``

The same numbers either way, bit for bit: every twin runs the plain code's operations in the plain code's order
(docs/how-it-works/speed.md says how that is checked).  A run's manifest records the setting.
"""

from __future__ import annotations

import contextlib
import functools
import os

MECHANISMS = ("compile", "batch", "share")
VARIABLE = "ATGRAPH_FASTER_PATHS"
PATHS = []  # (mechanism, the plain function, the function that imports its twin): see ``pairs``


def parse(text):
    """The mechanisms a setting turns off (a frozenset)."""
    text = (text or "on").strip().lower()
    if text == "on":
        return frozenset()
    if text == "off":
        return frozenset(MECHANISMS)
    if text.startswith("off:"):
        named = [name.strip() for name in text[4:].split(",") if name.strip()]
        unknown = sorted(set(named) - set(MECHANISMS))
        if named and not unknown:
            return frozenset(named)
    raise ValueError(
        f"{VARIABLE}={text!r}: on, off, or off: followed by some of {', '.join(MECHANISMS)} (for example off:compile)"
    )


OFF = parse(os.environ.get(VARIABLE))


def on(mechanism):
    """Whether a mechanism is on."""
    if mechanism not in MECHANISMS:
        raise ValueError(f"{mechanism!r} is not one of {', '.join(MECHANISMS)}")
    return mechanism not in OFF


def setting():
    """The switch as a run's manifest records it: {mechanism: on or not}."""
    return {name: name not in OFF for name in MECHANISMS}


def faster(mechanism, twin):
    """Declare the faster twin of the function this decorates.  ``twin``: a function without arguments that imports
    and returns the twin (called once, at the first call that goes to it)."""
    if mechanism not in MECHANISMS:
        raise ValueError(f"{mechanism!r} is not one of {', '.join(MECHANISMS)}")

    def declare(plain):
        found = []

        @functools.wraps(plain)
        def call(*args, **kwargs):
            if mechanism in OFF:
                return plain(*args, **kwargs)
            if not found:
                found.append(twin())
            return found[0](*args, **kwargs)

        call.plain = plain
        PATHS.append((mechanism, plain, twin))
        return call

    return declare


def pairs():
    """Every declared pair: (mechanism, the plain function's module and name, the twin's module and name)."""
    out = []
    for mechanism, plain, twin in PATHS:
        function = twin()
        out.append(
            (mechanism, f"{plain.__module__}.{plain.__qualname__}", f"{function.__module__}.{function.__qualname__}")
        )
    return out


def switch(text):
    """Set the switch in this process and, through the environment, in the processes it starts (``atgraph run
    --plain``; an embedding program).  Before the first worker is started."""
    global OFF
    OFF = parse(text)
    os.environ[VARIABLE] = (text or "on").strip().lower()


@contextlib.contextmanager
def switched(text):
    """The switch set to ``text`` inside the block, in this process (the tests' way; a run reads the environment)."""
    global OFF
    before = OFF
    OFF = parse(text)
    try:
        yield
    finally:
        OFF = before
