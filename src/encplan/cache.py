"""Bounded store for assembled request results.

A cache entry is keyed by the full request triple ``(preset, min_score,
limit)``: the floor and the limit both change the answer, so sharing an entry
between requests that differ in either would return the wrong list.

The resident count never exceeds ``capacity``.  A capacity of zero means
nothing is retained.  Victims are the least recently used entry, so a burst of
distinct requests cannot grow the store without bound and repeated questions
stay warm.
"""

from __future__ import annotations

from collections import OrderedDict


class Cache:
    """A small LRU key/value store with a bounded resident count."""

    def __init__(self, capacity=8):
        self.capacity = max(0, int(capacity))
        self._data = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key_of(spec):
        return (spec["preset"], spec["min_score"], spec["limit"])

    def get(self, spec):
        key = self.key_of(spec)
        if key in self._data:
            self.hits += 1
            self._data.move_to_end(key)
            return self._data[key]
        self.misses += 1
        return None

    def put(self, spec, value):
        if self.capacity <= 0:
            return
        key = self.key_of(spec)
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
            return
        self._data[key] = value
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "size": len(self._data)}

    def keys(self):
        return sorted(self._data, key=repr)
