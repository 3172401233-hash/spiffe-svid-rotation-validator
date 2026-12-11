"""Bounded in-memory containers with hard capacity limits.

Every cache used by the rotation machinery is backed by one of these
containers so that memory usage has a real, enforceable upper bound instead
of growing without limit under churn (selectors flapping, rotations, JWT
audience changes, ...).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class CapacityError(RuntimeError):
    """Raised when a bounded non-evicting structure is full."""


class BoundedLRUCache(Generic[K, V]):
    """Thread-safe LRU cache with a hard maximum number of entries.

    On insertion beyond ``capacity`` the least-recently-used entry is evicted.
    ``get``/``put`` count as access; a stale entry can therefore never be
    resurrected by an unbounded cache: an evicted or explicitly invalidated
    key is simply absent and must be re-validated against current state.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._data: OrderedDict[K, V] = OrderedDict()
        self._lock = threading.RLock()
        self.evictions = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def get(self, key: K) -> V | None:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: K, value: V) -> V | None:
        """Insert/update; return the evicted value, if any."""
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self._data[key] = value
                return None
            self._data[key] = value
            evicted: V | None = None
            if len(self._data) > self._capacity:
                _, evicted = self._data.popitem(last=False)
                self.evictions += 1
            return evicted

    def invalidate(self, key: K) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def invalidate_if(self, predicate: Callable[[K, V], bool]) -> int:
        """Remove every entry matching ``predicate``; return the count."""
        with self._lock:
            doomed = [k for k, v in self._data.items() if predicate(k, v)]
            for key in doomed:
                del self._data[key]
            return len(doomed)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __iter__(self) -> Iterator[K]:
        with self._lock:
            return iter(list(self._data))


class BoundedSet(Generic[K]):
    """Thread-safe set with a hard capacity; rejects instead of growing."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._data: set[K] = set()
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    def add(self, key: K) -> None:
        with self._lock:
            if key in self._data:
                return
            if len(self._data) >= self._capacity:
                raise CapacityError(
                    f"BoundedSet full: {len(self._data)}/{self._capacity}"
                )
            self._data.add(key)

    def discard(self, key: K) -> None:
        with self._lock:
            self._data.discard(key)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def snapshot(self) -> frozenset[K]:
        with self._lock:
            return frozenset(self._data)


class BoundedWaitRegistry(Generic[K, V]):
    """Bounded registry of one-shot waiters (e.g. workloads awaiting rotation).

    A waiter is registered under a key and removed on completion. The registry
    never holds more than ``capacity`` live waiters: if full, new registrations
    fail explicitly rather than silently growing memory. Each waiter carries a
    deadline so stale waiters can be reaped.
    """

    def __init__(self, capacity: int, clock: Callable[[], float] | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._clock = clock or _monotonic
        self._waiters: OrderedDict[K, tuple[V, float]] = OrderedDict()
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    def register(self, key: K, value: V, deadline: float) -> None:
        with self._lock:
            self.reap_expired()
            if key in self._waiters:
                self._waiters[key] = (value, deadline)
                return
            if len(self._waiters) >= self._capacity:
                raise CapacityError(
                    f"wait registry full: {len(self._waiters)}/{self._capacity}"
                )
            self._waiters[key] = (value, deadline)

    def complete(self, key: K) -> V | None:
        with self._lock:
            entry = self._waiters.pop(key, None)
            return entry[0] if entry is not None else None

    def reap_expired(self) -> int:
        now = self._clock()
        expired = [k for k, (_, deadline) in self._waiters.items() if deadline <= now]
        for key in expired:
            del self._waiters[key]
        return len(expired)

    def values(self) -> list[V]:
        with self._lock:
            self.reap_expired()
            return [value for value, _ in self._waiters.values()]

    def __len__(self) -> int:
        with self._lock:
            return len(self._waiters)


def _monotonic() -> float:
    import time

    return time.monotonic()
