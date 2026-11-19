"""Skim time periods (``network_los.yaml`` ``skim_time_periods``), as ``activitysim.core.los`` labels them."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd


class TimePeriods:
    """``skim_time_periods``: bins over model time periods and their labels."""

    def __init__(self, settings):
        tp = settings["skim_time_periods"]
        self.time_window = int(tp["time_window"])
        self.period_minutes = int(tp["period_minutes"])
        self.periods = list(tp["periods"])
        self.labels = list(tp["labels"])
        if self.time_window % self.period_minutes:
            raise ValueError("time_window is not a multiple of period_minutes")
        # SkimDict.time_label_dtype: ordered categorical of the distinct labels
        self.label_dtype = pd.api.types.CategoricalDtype(list(OrderedDict.fromkeys(self.labels)), ordered=True)

    @classmethod
    def from_configs(cls, configs):
        return cls(configs.settings("network_los.yaml"))

    def label(self, time_period, as_cat=True):
        """``Network_LOS.skim_time_period_label`` for a Series (right-closed bins)."""
        result = pd.cut(time_period, self.periods, labels=self.labels, ordered=False)
        return result.astype(self.label_dtype) if as_cat else result.astype(str)

    def label_of(self, values):
        """Labels of an integer array as a numpy object array (same bins)."""
        idx = np.digitize(np.asarray(values), self.periods, right=True) - 1
        if (idx < 0).any() or (idx >= len(self.labels)).any():
            raise ValueError("time period outside the skim time periods")
        return np.asarray(self.labels, dtype=object)[idx]
