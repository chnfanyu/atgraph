"""ActivitySim's random numbers (``activitysim.core.random``), bit for bit.

Every row of a channel's table has its own stream in every step::

    seed = (base_seed + hash32(channel) + hash32(step) + row_id) mod 2**32
    numpy.random.RandomState(seed), fast-forwarded by the row's draws so far in the step

with ``hash32(s)`` the low 32 bits of md5(s).  Re-seeding one ``RandomState`` gives the same stream as
building one per row (the same legacy MT19937 seeding) at a small fraction of the cost.
"""

from __future__ import annotations

import hashlib

import numpy as np

_MAX_SEED = 1 << 32
_MASK = 0xFFFFFFFF


def hash32(text):
    return int(hashlib.md5(text.encode("utf8")).hexdigest(), 16) & _MASK


class Channel:
    """One table's random-number streams within one step (offsets start at zero in every step)."""

    def __init__(self, name, step, base_seed=0):
        self.name, self.step, self.base_seed = name, step, int(base_seed)
        self.channel_seed = hash32(name)
        self.step_seed = hash32(step)
        self.offsets = {}
        self._generator = np.random.RandomState()

    def row_seeds(self, row_ids):
        ids = np.asarray(row_ids, dtype=np.int64)
        return (self.base_seed + self.channel_seed + self.step_seed + ids.astype(object)) % _MAX_SEED

    def random_for_rows(self, row_ids, n=1):
        """n uniforms in [0, 1) per row (rows must be distinct); advances each row's offset by n."""
        ids = [int(i) for i in np.asarray(row_ids)]
        if len(set(ids)) != len(ids):
            raise ValueError("random_for_rows: repeated row ids")
        out = np.empty((len(ids), n))
        g = self._generator
        base = (self.base_seed + self.channel_seed + self.step_seed) % _MAX_SEED
        for i, row in enumerate(ids):
            g.seed((base + row) % _MAX_SEED)
            off = self.offsets.get(row, 0)
            if off:
                g.rand(off)
            out[i] = g.rand(n)
            self.offsets[row] = off + n
        return out
