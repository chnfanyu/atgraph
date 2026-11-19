"""#6 auto_ownership_simulate, following ActivitySim 1.5.1 ``activitysim.abm.models.auto_ownership``.

Scope: no estimation and no tracing; a ``preprocessor`` or ``annotate_households`` in the settings is refused
(ARC's settings have neither), not ignored.

For every household:

1. ``households_merged``: the households joined with land use and accessibility on ``home_zone_id``;
2. the spec's expression values with the model constants as locals (no skims);
3. utilities; the logit: nested when the settings say NL (ARC:
   LOW_CAR {car0, car1}, MORE_CAR {car2, car3plus}), with the nest coefficients as the settings give them
   (ActivitySim does not evaluate them against the coefficients file in this step);
4. one uniform per household from the ``households`` channel (step ``auto_ownership_simulate``); the choice
   is the position in the spec's alternatives, int32 as ActivitySim's ``choice_maker`` returns it, assigned as
   ``auto_ownership`` (ARC's input households already carry that column: ActivitySim overwrites it in place).

Portions adapted from ActivitySim (BSD-3-Clause); see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import logit as _logit
from ..random import Channel
from ..tables import households_merged, plain_tables

STEP = "auto_ownership_simulate"
COLUMN = "auto_ownership"
_REFUSED = ("preprocessor", "annotate_households", "annotate_persons")


class Model:
    """The configuration of #6, read once."""

    def __init__(self, configs, settings_file="auto_ownership.yaml"):
        s = configs.settings(settings_file)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.coefficients = configs.model_coefficients(s)
        self.spec = _config.eval_coefficients(configs.model_spec(s["SPEC"]), self.coefficients)
        self.alternatives = list(self.spec.columns)
        logit_type = s.get("LOGIT_TYPE", "MNL")
        self.nests = None
        if logit_type == "NL":
            self.nests = s["NESTS"]
            if sorted(_logit.leaf_names(self.nests)) != sorted(self.alternatives):
                raise _config.ConfigError("nest leaves differ from the spec's alternatives")
        elif logit_type != "MNL":
            raise NotImplementedError(f"{settings_file}: LOGIT_TYPE {logit_type!r}")
        self.constants = dict(s.get("CONSTANTS") or {})
        self.global_constants = configs.global_constants()


@dataclass
class Result:
    utilities: np.ndarray
    probabilities: np.ndarray
    rands: np.ndarray
    choices: np.ndarray  # int32 positions in ``alternatives``
    households: pd.DataFrame  # the households table with ``auto_ownership``
    timing: dict = field(default_factory=dict)


def evaluate(model, choosers):
    """Steps 2-3 for every row of ``choosers`` (a ``households_merged`` table, or one built like it)."""
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    X = _expr.expression_values(model.spec, choosers, env)
    U = _expr.utilities(X, model.spec.to_numpy())
    if model.nests is not None:
        P, _ = _logit.nested_logit(U, model.alternatives, model.nests)
    else:
        P = _logit.utils_to_probs(U)
    return U, P


def run(model, tables, base_seed=0):
    """The whole step on a state's tables; returns the new households table and what produced it."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in ("households", "land_use", "accessibility")})
    households = tables["households"]
    # ARC's households arrive with an ``auto_ownership`` column; ActivitySim's assignment overwrites it in place
    # (same position, the choices' int32 dtype), or appends the column when there is none
    choosers = households_merged(households, tables["land_use"], tables["accessibility"])
    if not choosers.index.equals(households.index):
        raise ValueError("households_merged lost or reordered households")
    t1 = time.perf_counter()
    U, P = evaluate(model, choosers)
    bad = np.abs(P.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} households have probabilities that do not sum to one")
    t2 = time.perf_counter()
    rands = Channel("households", STEP, base_seed).random_for_rows(choosers.index.to_numpy(), 1)[:, 0]
    choices = _logit.make_choices(P, rands).astype(np.int32)
    out = households.copy()
    out[COLUMN] = pd.Series(choices, index=choosers.index)
    return Result(U, P, rands, choices, out, dict(merge=t1 - t0, evaluate=t2 - t1, choice=time.perf_counter() - t2))
