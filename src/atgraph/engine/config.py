"""Configuration files, read the way ActivitySim 1.5.1 reads them.

A configuration is a stack of directories searched in order (ActivitySim's ``FileSystem`` with several
``-c`` directories).  A settings file found first wins; ``inherit_settings: True`` in it continues the
search and fills in keys it does not set.  Expression and coefficient files follow
``activitysim.core.simulate`` (``read_model_spec``, ``get_segment_coefficients``, ``eval_coefficients``)
and ``activitysim.core.assign`` (``read_assignment_spec``, ``evaluate_constants``).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPEC_DESCRIPTION_NAME = "Description"
SPEC_EXPRESSION_NAME = "Expression"
SPEC_LABEL_NAME = "Label"

# activitysim.core.assign.read_assignment_spec: na_values with keep_default_na=False
# Adapted from ActivitySim 1.5.1: activitysim/core/assign.py (BSD-3-Clause).
_ASSIGNMENT_NA = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "n/a",
    "nan",
    "null",
]


class ConfigError(Exception):
    """A configuration the engine cannot read as ActivitySim would."""


class Configs:
    """A stack of configuration directories, searched in order."""

    def __init__(self, directories):
        self.directories = tuple(Path(d) for d in directories)
        if not self.directories:
            raise ConfigError("no configuration directories")
        for d in self.directories:
            if not d.is_dir():
                raise ConfigError(f"not a configuration directory: {d}")

    def path(self, name):
        """First directory's copy of ``name`` (ActivitySim's ``get_config_file_path``)."""
        for d in self.directories:
            p = d / name
            if p.exists():
                return p
        raise ConfigError(f"{name} is in none of the configuration directories")

    def settings(self, name, mandatory=True):
        """A settings file with ``inherit_settings`` (keys of earlier directories win)."""
        merged, found = {}, False
        for d in self.directories:
            p = d / name
            if not p.exists():
                continue
            found = True
            with open(p) as fh:
                content = yaml.load(fh, Loader=yaml.SafeLoader) or {}
            inherit = content.pop("inherit_settings", False)
            for key, value in content.items():
                merged.setdefault(key, value)
            if inherit is not True:
                if inherit not in (False, None):
                    raise ConfigError(f"{p}: inherit_settings other than true/false is not supported")
                break
        if mandatory and not found:
            raise ConfigError(f"{name} is in none of the configuration directories")
        return merged

    def global_constants(self):
        """``constants.yaml`` (``State.get_global_constants``); empty if there is none."""
        return self.settings("constants.yaml", mandatory=False)

    # Adapted from ActivitySim 1.5.1: activitysim/core/simulate.py (BSD-3-Clause).
    def model_spec(self, file_name):
        """``activitysim.core.simulate.read_model_spec``: Expression index (uniquified), optional Label level."""
        file_name = str(file_name)
        if not file_name.lower().endswith(".csv"):
            file_name = f"{file_name}.csv"
        spec = pd.read_csv(self.path(file_name), comment="#")
        spec = spec.dropna(subset=[SPEC_EXPRESSION_NAME])
        if SPEC_DESCRIPTION_NAME in spec.columns:
            spec = spec.drop(SPEC_DESCRIPTION_NAME, axis=1)
        spec = spec.set_index(SPEC_EXPRESSION_NAME).fillna(0)
        _uniquify_spec_index(spec)
        if SPEC_LABEL_NAME in spec:
            spec = spec.set_index(SPEC_LABEL_NAME, append=True)
        return spec

    def assignment_spec(self, file_name):
        """``activitysim.core.assign.read_assignment_spec``: columns target, expression, description."""
        file_name = str(file_name)
        if not file_name.endswith(".csv"):
            file_name = f"{file_name}.csv"
        cfg = pd.read_csv(self.path(file_name), comment="#", na_values=_ASSIGNMENT_NA, keep_default_na=False)
        cfg = cfg.rename(columns={"Target": "target", "Expression": "expression", "Description": "description"})
        if "description" not in cfg.columns:
            cfg["description"] = ""
        cfg["target"] = cfg["target"].str.strip()
        cfg["expression"] = cfg["expression"].str.strip()
        return cfg

    def segment_coefficients(self, model_settings, segment):
        """``activitysim.core.simulate.get_segment_coefficients`` (legacy and templated forms)."""
        coefficients = model_settings.get("COEFFICIENTS")
        template = model_settings.get("COEFFICIENT_TEMPLATE")
        if coefficients is not None and template is not None:
            values = pd.read_csv(self.path(coefficients), comment="#", index_col="coefficient_name")
            _check_coefficients(values, coefficients)
            tmpl = pd.read_csv(self.path(template), comment="#", index_col="coefficient_name")
            tmpl = tmpl.where(~tmpl.isnull(), np.broadcast_to(tmpl.index.values[:, None], tmpl.shape))
            column = tmpl[segment].map(values["value"]).astype(float)
            if column.isnull().any():
                raise ConfigError(f"{template}: coefficients missing for {list(column[column.isnull()].index)}")
            return column.to_dict()
        legacy = (
            "COEFFICIENTS"
            if coefficients is not None
            else ("LEGACY_COEFFICIENTS" if "LEGACY_COEFFICIENTS" in model_settings else None)
        )
        if legacy is None:
            raise ConfigError("no COEFFICIENTS setting")
        omnibus = pd.read_csv(self.path(model_settings[legacy]), comment="#", index_col="coefficient_name")
        if segment not in omnibus.columns:
            raise ConfigError(f"{model_settings[legacy]}: no column {segment!r}")
        return evaluate_constants(omnibus[segment], model_settings.get("CONSTANTS", {}) or {})

    # Adapted from ActivitySim 1.5.1: activitysim/core/simulate.py (BSD-3-Clause).
    def model_alts(self, file_name, set_index=None):
        """``activitysim.core.simulate.read_model_alts``: an alternatives file, optionally indexed."""
        df = pd.read_csv(self.path(file_name), comment="#")
        if set_index:
            df.set_index(set_index, inplace=True)
        return df

    def model_coefficients(self, model_settings):
        """``read_model_coefficients`` (one COEFFICIENTS file) as the dict ``eval_coefficients`` evaluates with."""
        name = model_settings["COEFFICIENTS"]
        values = pd.read_csv(self.path(name), comment="#", index_col="coefficient_name")
        _check_coefficients(values, name)
        return values["value"].to_dict()


# Adapted from ActivitySim 1.5.1: activitysim/core/simulate.py (BSD-3-Clause).
def _uniquify_spec_index(spec):
    """``activitysim.core.simulate.uniquify_spec_index``: a repeated expression gets ' # (n)'."""
    keys = OrderedDict()
    for expr in spec.index:
        key, n = expr, 1
        while key in keys:
            n += 1
            key = f"{expr} # ({n})"
        keys[key] = expr
    name = spec.index.name
    spec.index = list(keys.keys())
    spec.index.name = name


def _check_coefficients(values, file_name):
    if values.index.duplicated().any():
        raise ConfigError(f"duplicate coefficients in {file_name}")
    if values["value"].isnull().any():
        raise ConfigError(f"null coefficients in {file_name}")


# Adapted from ActivitySim 1.5.1: activitysim/core/assign.py (BSD-3-Clause).
def evaluate_constants(expressions, constants):
    """``activitysim.core.assign.evaluate_constants``: each value may use the ones before it."""
    d = {}
    for k, v in expressions.items():
        d[k] = eval(str(v), d.copy(), constants)
    return d


# Adapted from ActivitySim 1.5.1: activitysim/core/simulate.py (BSD-3-Clause).
def eval_coefficients(spec, coefficients):
    """``activitysim.core.simulate.eval_coefficients`` with sharrow off and no estimation.

    Every cell is evaluated against the coefficients and stored as float32 (ActivitySim's cast); rows
    that are zero for every alternative are dropped.
    """
    spec = spec.copy()
    for c in spec.columns:
        if c == SPEC_LABEL_NAME:
            continue
        spec[c] = spec[c].apply(lambda x: eval(str(x), {}, coefficients)).astype(np.float32)
    zero_rows = (spec == 0).all(axis=1)
    if zero_rows.any():
        spec = spec.loc[~zero_rows]
    return spec


def nest_spec_with_coefficients(nests, coefficients):
    """``activitysim.core.simulate.eval_nest_coefficients`` on the plain dict tree of the yaml file."""

    def walk(node):
        if isinstance(node, str):
            return node
        out = dict(node)
        c = out.get("coefficient")
        if isinstance(c, str):
            if c not in coefficients:
                raise ConfigError(f"nest coefficient {c!r} not among the coefficients")
            out["coefficient"] = coefficients[c]
        out["alternatives"] = [walk(a) for a in node["alternatives"]]
        return out

    return walk(nests)
