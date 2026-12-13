"""The switch of the faster paths (``atgraph.engine.speed``): its settings, and that a declared twin is called while its
mechanism is on and the plain code otherwise."""

import os

import pytest

from atgraph.engine import speed


def test_the_settings():
    assert speed.parse(None) == frozenset() and speed.parse("") == frozenset() and speed.parse("on") == frozenset()
    assert speed.parse("off") == frozenset(speed.MECHANISMS)
    assert speed.parse("off:compile") == {"compile"}
    assert speed.parse(" OFF: share , batch ") == {"share", "batch"}
    for wrong in ("no", "off:", "off:fast", "on:compile", "compile"):
        with pytest.raises(ValueError, match=speed.VARIABLE):
            speed.parse(wrong)


def _twin(x, scale=1):
    return ("twin", x * scale)


@speed.faster("compile", lambda: _twin)
def _plain(x, scale=1):
    """The plain code."""
    return ("plain", x * scale)


def test_a_call_goes_to_the_twin_while_its_mechanism_is_on():
    assert ("compile", f"{__name__}._plain", f"{__name__}._twin") in speed.pairs()
    assert _plain.__name__ == "_plain" and _plain.__doc__ == "The plain code."
    with speed.switched("on"):
        assert speed.on("compile") and _plain(2, scale=3) == ("twin", 6)
        assert _plain.plain(2, scale=3) == ("plain", 6)
    with speed.switched("off"):
        assert not speed.on("compile") and _plain(2) == ("plain", 2)
        assert speed.setting() == {"compile": False, "batch": False, "share": False}
    with speed.switched("off:share"):
        assert _plain(2) == ("twin", 2)
        assert speed.setting() == {"compile": True, "batch": True, "share": False}
    with speed.switched("off:compile"):
        assert _plain(2) == ("plain", 2)


def test_what_is_not_a_mechanism_or_a_target_is_refused():
    with pytest.raises(ValueError):
        speed.on("faster")
    with pytest.raises(ValueError):
        speed.faster("fast", lambda: _twin)


def test_the_switch_is_put_back():
    before = speed.OFF
    with pytest.raises(RuntimeError):
        with speed.switched("off"):
            raise RuntimeError
    assert speed.OFF == before


def test_switch_sets_the_environment_for_the_processes_started_after(monkeypatch):
    monkeypatch.setenv(speed.VARIABLE, "on")
    before = speed.OFF
    try:
        speed.switch("off:batch")
        assert speed.OFF == {"batch"} and os.environ[speed.VARIABLE] == "off:batch"
    finally:
        speed.OFF = before


def test_every_declared_function_has_its_twin():
    import atgraph.engine.run.region  # noqa: F401  the engine's steps
    import atgraph.expect.stage5  # noqa: F401  the expected tables

    declared = [row for row in speed.pairs() if row[1].startswith("atgraph.")]
    assert len(declared) >= 9
    for mechanism, plain, twin in declared:
        assert mechanism in speed.MECHANISMS and twin.startswith("atgraph.") and plain != twin
        if plain.startswith("atgraph.engine."):
            assert twin.startswith("atgraph.engine."), f"{plain}: a twin outside the engine ({twin})"
