"""Logit models and choices, following ``activitysim.core.logit`` and ``activitysim.core.simulate``.

Nested logit (``eval_nl``): leaf utilities are divided by the product of the nest coefficients above
them and exponentiated; a nest's exponentiated utility is exp(coefficient * log(sum of its children's));
within each nest the children's probabilities are their shares of that sum (values at or below 1e-300
count as zero); a leaf's probability is the product of the shares along its path; the logsum is the
log of the root's exponentiated utility.  Choices (``make_choices`` / ``choosing.choice_maker``)
subtract each alternative's probability from the random number in column order and take the first
alternative at which it reaches zero.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import numpy as np

from . import speed

EXP_UTIL_MIN = 1e-300
PROB_MIN = 0.0
PROB_MAX = 1.0


# Adapted from ActivitySim 1.5.1: activitysim/core/logit.py (BSD-3-Clause).
class Nest:
    """A node or leaf of the nest tree (``activitysim.core.logit.Nest``)."""

    def __init__(self, name, level, coefficient, product_of_coefficients, ancestors, alternatives):
        self.name = name
        self.level = level
        self.coefficient = coefficient
        self.product_of_coefficients = product_of_coefficients
        self.ancestors = ancestors
        self.alternatives = alternatives  # None for a leaf

    @property
    def is_leaf(self):
        return self.alternatives is None


def each_nest(spec, post_order=False, _parent=None):
    """Nodes and leaves in pre-order (or post-order), with level, path product and ancestors."""
    parent_level = _parent.level if _parent else 0
    parent_product = _parent.product_of_coefficients if _parent else 1
    parent_ancestors = _parent.ancestors if _parent else []
    if isinstance(spec, str):
        yield Nest(spec, parent_level + 1, 0, parent_product, parent_ancestors + [spec], None)
        return
    name, coefficient = spec["name"], spec["coefficient"]
    if not isinstance(coefficient, (int, float)):
        raise ValueError(f"nest {name!r}: coefficient {coefficient!r} is not a number")
    alternatives = [a if isinstance(a, str) else a["name"] for a in spec["alternatives"]]
    nest = Nest(
        name, parent_level + 1, coefficient, parent_product * coefficient, parent_ancestors + [name], alternatives
    )
    if not post_order:
        yield nest
    for child in spec["alternatives"]:
        yield from each_nest(child, post_order, nest)
    if post_order:
        yield nest


def leaf_names(spec):
    return [n.name for n in each_nest(spec) if n.is_leaf]


def nested_logit(raw_utilities, alternatives, nest_spec):
    """Leaf probabilities (n, A) in ``alternatives`` order and logsums (n,) of a nested logit."""
    U = np.asarray(raw_utilities, dtype=np.float64)
    column = {a: j for j, a in enumerate(alternatives)}
    nests = list(each_nest(nest_spec, post_order=True))
    names = [n.name for n in nests]
    if len(set(names)) != len(names):
        raise ValueError("duplicate nest names")
    if sorted(n.name for n in nests if n.is_leaf) != sorted(alternatives):
        raise ValueError("nest leaves differ from the spec's alternatives")
    exp_u = {}
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for nest in nests:  # post-order: children first
            if nest.is_leaf:
                v = U[:, column[nest.name]] / nest.product_of_coefficients
            else:
                s = exp_u[nest.alternatives[0]].copy()
                for a in nest.alternatives[1:]:
                    s = s + exp_u[a]
                v = nest.coefficient * np.log(s)
            exp_u[nest.name] = np.exp(v)
        shares = {}
        for nest in each_nest(nest_spec):  # pre-order
            if nest.is_leaf:
                continue
            kids = [np.where(exp_u[a] <= EXP_UTIL_MIN, 0.0, exp_u[a]) for a in nest.alternatives]
            s = kids[0].copy()
            for k in kids[1:]:
                s = s + k
            for a, k in zip(nest.alternatives, kids):
                p = k / s
                p = np.where(np.isnan(p), PROB_MIN, p)
                shares[a] = np.clip(p, PROB_MIN, PROB_MAX)
        root = nests[-1]
        logsums = np.log(exp_u[root.name])
    P = np.empty_like(U)
    for nest in each_nest(nest_spec):
        if not nest.is_leaf:
            continue
        path = nest.ancestors[1:]
        p = shares[path[0]].copy()
        for a in path[1:]:
            p = p * shares[a]
        P[:, column[nest.name]] = p
    return P, logsums


def _compiled_utils_to_probs():
    from .compiled import probs

    return probs.utils_to_probs


def _compiled_utils_to_probs_logsums():
    from .compiled import probs

    return probs.utils_to_probs_logsums


# Adapted from ActivitySim 1.5.1: activitysim/core/logit.py (BSD-3-Clause).
@speed.faster("compile", _compiled_utils_to_probs)
def utils_to_probs(utils, exponentiated=False, allow_zero_probs=False, overflow_protection=True):
    """``activitysim.core.logit.utils_to_probs`` on a DataFrame or 2-D array; returns a new array.

    With overflow protection each row is shifted by its maximum before exponentiation.  Exponentiated
    values at or below 1e-300 become zero; rows are normalised by ``sum(axis=1)``.  The array is taken
    as ActivitySim takes it (``DataFrame.values``) and copied in its own memory order, so the row sums
    reduce in the same order and have the same bits.  A row whose sum is zero or infinite is an error
    unless zero probabilities are allowed (nested logit nests).
    """
    arr = utils.values if hasattr(utils, "values") and not isinstance(utils, np.ndarray) else np.asarray(utils)
    utils_arr = np.asarray(arr, dtype=np.float64).copy(order="K")
    if allow_zero_probs:
        overflow_protection = False
    if overflow_protection:
        utils_arr -= utils_arr.max(1, keepdims=True)
    if not exponentiated:
        utils_arr = np.exp(utils_arr)
    np.putmask(utils_arr, utils_arr <= EXP_UTIL_MIN, 0)
    arr_sum = utils_arr.sum(axis=1)
    if not allow_zero_probs and (arr_sum == 0.0).any():
        raise ValueError(f"{int((arr_sum == 0.0).sum())} choosers have all probabilities zero")
    if np.isinf(arr_sum).any():
        raise ValueError(f"{int(np.isinf(arr_sum).sum())} choosers have infinite exponentiated utilities")
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(utils_arr, arr_sum.reshape(len(utils_arr), 1), out=utils_arr)
    np.putmask(utils_arr, np.isnan(utils_arr), PROB_MIN)
    np.clip(utils_arr, PROB_MIN, PROB_MAX, out=utils_arr)
    return utils_arr


# Adapted from ActivitySim 1.5.1: activitysim/core/logit.py (BSD-3-Clause).
@speed.faster("compile", _compiled_utils_to_probs_logsums)
def utils_to_probs_logsums(utils, allow_zero_probs=False):
    """``utils_to_probs(..., return_logsums=True)``: (probabilities, logsums), in ActivitySim's order.  Without zero
    probabilities (overflow protection) each row is shifted by its maximum; then the exponentials, those at or below
    1e-300 zeroed, the row sums, the logsums ``log(sum)`` (plus the shift), and the normalisation as
    ``utils_to_probs`` does.  With zero probabilities allowed there is no shift and a row whose sum is zero has the
    logsum -inf and all probabilities zero."""
    arr = utils.values if hasattr(utils, "values") and not isinstance(utils, np.ndarray) else np.asarray(utils)
    utils_arr = np.asarray(arr, dtype=np.float64).copy(order="K")
    shifts = None
    if not allow_zero_probs:
        shifts = utils_arr.max(1, keepdims=True)
        utils_arr -= shifts
    utils_arr = np.exp(utils_arr)
    np.putmask(utils_arr, utils_arr <= EXP_UTIL_MIN, 0)
    arr_sum = utils_arr.sum(axis=1)
    with np.errstate(divide="ignore"):
        logsums = np.log(arr_sum)
    if shifts is not None:
        logsums += np.squeeze(shifts, 1)
    if not allow_zero_probs and (arr_sum == 0.0).any():
        raise ValueError(f"{int((arr_sum == 0.0).sum())} choosers have all probabilities zero")
    if np.isinf(arr_sum).any():
        raise ValueError(f"{int(np.isinf(arr_sum).sum())} choosers have infinite exponentiated utilities")
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(utils_arr, arr_sum.reshape(len(utils_arr), 1), out=utils_arr)
    np.putmask(utils_arr, np.isnan(utils_arr), PROB_MIN)
    np.clip(utils_arr, PROB_MIN, PROB_MAX, out=utils_arr)
    return utils_arr, logsums


def make_choices(probabilities, rands):
    """``choosing.choice_maker``: z = u - p_0 - p_1 - ...; the first column at which z <= 0.

    Rows that never reach zero (probabilities summing below the random number) take the first
    alternative of largest probability, as ActivitySim does; a row of all-zero probabilities is an
    error (ActivitySim would leave it undefined).
    """
    P = np.asarray(probabilities, dtype=np.float64)
    z = np.asarray(rands, dtype=np.float64).reshape(-1).copy()
    if len(z) != P.shape[0]:
        raise ValueError("one random number per chooser")
    out = np.full(P.shape[0], -1, dtype=np.int64)
    for col in range(P.shape[1]):
        z = z - P[:, col]
        hit = (out < 0) & (z <= 0)
        out[hit] = col
    left = out < 0
    if left.any():
        rows = P[left]
        if (rows.max(axis=1) <= 0).any():
            raise ValueError("a chooser has no alternative with positive probability")
        out[left] = rows.argmax(axis=1)
    return out
