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

    # A row's place in its stream, for results kept and given again (``memo``): the row draws
    # ``RandomState(seed)`` from ``offset`` on, so two rows with both equal draw the same numbers.

    def stream_kind(self):
        return "numpy RandomState by (seed, offset)"

    def stream_positions(self, row_ids):
        """Each row's (seed, offset) now."""
        ids = np.asarray(row_ids, dtype=np.int64)
        base = (self.base_seed + self.channel_seed + self.step_seed) % _MAX_SEED
        offsets = np.fromiter((self.offsets.get(row, 0) for row in ids.tolist()), dtype=np.int64, count=len(ids))
        return (base + ids) % _MAX_SEED, offsets

    def stream_advance(self, row_ids, counts):
        """Each row moved on by its count of numbers, as if it had drawn them."""
        for row, count in zip(np.asarray(row_ids).tolist(), np.asarray(counts).tolist()):
            if count:
                self.offsets[row] = self.offsets.get(row, 0) + count

    def stream_set(self, row_ids, offsets):
        """Each row put at its offset (0: as before its first draw)."""
        for row, offset in zip(np.asarray(row_ids).tolist(), np.asarray(offsets).tolist()):
            if offset:
                self.offsets[row] = offset
            else:
                self.offsets.pop(row, None)
