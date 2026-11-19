"""#7 free_parking, following ActivitySim 1.5.1 ``activitysim.abm.models.free_parking``.

Scope: no estimation and no tracing; a ``preprocessor`` or ``annotate_persons`` in the settings is refused (ARC's
settings have neither), not ignored.

For every person with a workplace (``workplace_zone_id > -1``) of ``persons_merged``: the spec's expression
values with the model constants as locals; utilities; the logit
(ARC: MNL, alternatives free and pay); one uniform per chooser from the ``persons`` channel (step
``free_parking``).  ``free_parking_at_work`` is (choice == FREE_PARKING_ALT), reindexed onto every person,
missing values filled with 0 and cast to bool: ActivitySim's pandas operations, kept as written.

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
from ..tables import persons_merged, plain_tables

STEP = "free_parking"
COLUMN = "free_parking_at_work"
_REFUSED = ("preprocessor", "annotate_persons", "annotate_households")


class Model:
    """The configuration of #7, read once."""

    def __init__(self, configs, settings_file="free_parking.yaml"):
        s = configs.settings(settings_file)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.free_alt = int(s["FREE_PARKING_ALT"])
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
    choosers: pd.Index
    utilities: np.ndarray
    probabilities: np.ndarray
    rands: np.ndarray
    choices: np.ndarray  # int32 positions in ``alternatives``
    persons: pd.DataFrame  # the persons table with ``free_parking_at_work``
    timing: dict = field(default_factory=dict)


def evaluate(model, choosers):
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
    """The whole step on a state's tables; returns the new persons table and what produced it."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in ("persons", "households", "land_use", "accessibility")})
    merged = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    choosers = merged[merged.workplace_zone_id > -1]
    t1 = time.perf_counter()
    U, P = evaluate(model, choosers)
    bad = np.abs(P.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} persons have probabilities that do not sum to one")
    t2 = time.perf_counter()
    rands = Channel("persons", STEP, base_seed).random_for_rows(choosers.index.to_numpy(), 1)[:, 0]
    choices = _logit.make_choices(P, rands).astype(np.int32)
    chosen = pd.Series(choices, index=choosers.index) == model.free_alt
    persons = tables["persons"].copy()
    persons[COLUMN] = chosen.reindex(persons.index).fillna(0).astype(bool)
    return Result(
        choosers.index,
        U,
        P,
        rands,
        choices,
        persons,
        dict(merge=t1 - t0, evaluate=t2 - t1, choice=time.perf_counter() - t2),
    )
