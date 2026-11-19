"""The shadow-price arithmetic against ActivitySim's own methods, on random tables.

The oracle is ``activitysim.abm.tables.shadow_pricing.ShadowPriceCalculator`` itself: its methods
``update_shadow_prices``, ``check_fit`` and ``set_choices`` are called on a bare object that carries only the
attributes they read.  The tables include zones nobody chose (their price is kept), zero desired sizes and zero
counts (the divisions give inf and NaN there).  The prices must come out as the same doubles.

These tests need ActivitySim 1.5.1 in the interpreter and are skipped without it.  The last test needs nothing.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from atgraph.engine.run import steps, sync

SEGMENTS = {"white_collar": 1, "service": 2, "health": 3}
DAMPING = 0.7
THRESHOLDS = dict(SIZE_THRESHOLD=10, PERCENT_TOLERANCE=5, FAIL_THRESHOLD=10)


def same(a, b):
    """The same index, columns and doubles (NaN in the same places)."""
    return bool(
        a.index.equals(b.index)
        and list(a.columns) == list(b.columns)
        and np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)
    )


def tables(seed, zones=400):
    rng = np.random.default_rng(seed)
    index = pd.Index(np.arange(zones), name="zone_id")
    desired = pd.DataFrame(rng.gamma(2.0, 40.0, (zones, 3)), index=index, columns=list(SEGMENTS))
    desired[rng.random((zones, 3)) < 0.15] = 0.0  # zones without attractions
    modeled = pd.DataFrame(rng.poisson(60.0, (zones, 3)), index=index, columns=list(SEGMENTS)).astype(int)
    modeled[rng.random((zones, 3)) < 0.2] = 0  # zones nobody chose
    prices = pd.DataFrame(np.exp(rng.normal(0.0, 1.5, (zones, 3))), index=index, columns=list(SEGMENTS))
    return desired, modeled, prices


@pytest.fixture(scope="module")
def activitysim():
    module = pytest.importorskip("activitysim.abm.tables.shadow_pricing")
    settings = module.ShadowPriceSettings(SHADOW_PRICE_METHOD="ctramp", DAMPING_FACTOR=DAMPING, **THRESHOLDS)
    return module.ShadowPriceCalculator, settings


@pytest.mark.activitysim
@pytest.mark.parametrize("seed", range(5))
def test_the_next_prices_are_activitysims_doubles(activitysim, seed):
    calculator, settings = activitysim
    desired, modeled, prices = tables(seed)
    theirs = SimpleNamespace(
        use_shadow_pricing=True,
        shadow_settings=settings,
        desired_size=desired,
        modeled_size=modeled,
        shadow_prices=prices.copy(),
    )
    calculator.update_shadow_prices(theirs, None)
    ours = sync.update(prices, desired, modeled, DAMPING)
    assert same(ours, theirs.shadow_prices)
    unchosen = (modeled == 0).to_numpy()
    assert unchosen.any() and np.array_equal(ours.to_numpy()[unchosen], prices.to_numpy()[unchosen])


@pytest.mark.activitysim
@pytest.mark.parametrize("seed", range(5))
def test_the_convergence_test_is_activitysims(activitysim, seed):
    calculator, settings = activitysim
    desired, modeled, _ = tables(seed)
    theirs = SimpleNamespace(
        use_shadow_pricing=True,
        shadow_settings=settings,
        desired_size=desired,
        modeled_size=modeled,
        num_fail=pd.DataFrame(index=desired.columns),
        max_abs_diff=pd.DataFrame(index=desired.columns),
        max_rel_diff=pd.DataFrame(index=desired.columns),
        choices_by_iteration=pd.DataFrame(),
        model_selector="workplace",
        max_iterations=5,
    )
    converged = calculator.check_fit(theirs, None, 1)
    ours = sync.check_fit(desired, modeled, size_threshold=10, percent_tolerance=5, fail_threshold=10)
    assert ours["converged"] == converged
    assert ours["num_fail"].equals(theirs.num_fail["iter1"])
    assert ours["max_abs_diff"].equals(theirs.max_abs_diff["iter1"])
    assert np.array_equal(ours["max_rel_diff"].to_numpy(), theirs.max_rel_diff["iter1"].to_numpy(), equal_nan=True)


@pytest.mark.activitysim
@pytest.mark.parametrize("seed", range(5))
def test_the_modeled_sizes_are_activitysims_counts(activitysim, seed):
    calculator, _ = activitysim
    desired, _, _ = tables(seed)
    rng = np.random.default_rng(100 + seed)
    ids = pd.Index(np.sort(rng.choice(10**6, 5000, replace=False)), name="person_id")
    persons = pd.DataFrame(
        {"zone": rng.integers(0, 380, len(ids)), "segment": rng.integers(1, 4, len(ids))},  # zones 380.. unchosen
        index=ids,
    )
    theirs = SimpleNamespace(desired_size=desired, segment_ids=SEGMENTS, num_processes=1)
    calculator.set_choices(theirs, persons["zone"].rename("choice"), persons["segment"])
    ours = steps.modeled_size(persons, "zone", "segment", SEGMENTS, desired)
    assert same(ours, theirs.modeled_size)
    assert ours.dtypes.equals(theirs.modeled_size.dtypes)
    assert int(ours.to_numpy().sum()) == len(persons)


@pytest.mark.activitysim
def test_five_iterations_from_a_cold_start(activitysim):
    calculator, settings = activitysim
    desired, modeled, _ = tables(42)
    ours = pd.DataFrame(data=1.0, columns=desired.columns, index=desired.index)
    theirs = SimpleNamespace(
        use_shadow_pricing=True,
        shadow_settings=settings,
        desired_size=desired,
        modeled_size=None,
        shadow_prices=ours.copy(),
    )
    for iteration in range(2, 6):
        counts = (modeled * (0.6 + 0.1 * iteration)).astype(int)
        theirs.modeled_size = counts
        calculator.update_shadow_prices(theirs, None)
        ours = sync.update(ours, desired, counts, DAMPING)
        assert same(ours, theirs.shadow_prices)


def test_what_must_differ_or_be_refused():
    desired, modeled, prices = tables(7)
    assert not same(sync.update(prices, desired, modeled, 0.7), sync.update(prices, desired, modeled, 0.5))
    for damping in (0.0, 1.5):
        with pytest.raises(ValueError):
            sync.update(prices, desired, modeled, damping)
    with pytest.raises(ValueError):  # tables of different zones
        sync.update(prices.iloc[1:], desired, modeled, 0.7)
    exact = sync.check_fit(
        desired, desired.round().astype(int), size_threshold=10, percent_tolerance=5, fail_threshold=10
    )
    far = sync.check_fit(desired, (desired * 3).astype(int), size_threshold=10, percent_tolerance=5, fail_threshold=10)
    assert exact["converged"] and not far["converged"]
