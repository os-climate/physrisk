"""Storage of per-event values (e.g. losses for each simulated year) for summary statistics.

A store receives values for slices of the events: an array with a value per event, or a
single (0-d) value for every event in the slice. A single value for every event, e.g.
add(slice(None), 0.5), is held as a constant. Values not supplied are zero. Two
implementations:

- FullStore keeps every event's value: memory proportional to the number of events.
- TailStore keeps only what the summary statistics need: the largest values (enough for
  quantiles at or above a minimum quantile), a running sum and the constant. Zeros are
  never stored, so memory is at most the tail size and often much less where losses
  are sparse.

Per-event values are stored as float32, halving memory; sums and constants are float64,
so the mean is not affected by the rounding.
"""

from typing import Optional, Protocol

import numpy as np


# dtype in which per-event values are stored
STORE_DTYPE = np.float32


def tail_size(n_events: int, min_quantile: float) -> int:
    """Number of largest values needed to compute, by linear interpolation (numpy's
    default method), any quantile at or above min_quantile of n_events values."""
    # the quantile q interpolates between ascending positions floor((n - 1) q) and the
    # position after; one extra value guards against rounding in the floor
    lowest_position = int(np.floor((n_events - 1) * min_quantile))
    return min(n_events, n_events - lowest_position + 1)


class EventStore(Protocol):
    @property
    def constant(self) -> float:
        """The part of every event's value that is the same in every event."""
        ...

    def add(self, events: slice, values: np.ndarray | float) -> None:
        """Add values for the given events; a 0-d value applies to every event in the
        slice."""
        ...

    def quantiles(self, q: np.ndarray) -> np.ndarray: ...

    def mean(self) -> float: ...

    def semi_standard_deviation(self) -> tuple[float, bool]:
        """Upside semi-standard deviation over all events, and whether it is approximate."""
        ...

    def event_values(self) -> Optional[np.ndarray]:
        """Value of every event (0-d if the same in every event), if retained."""
        ...


def _covers_all(events: slice, n_events: int) -> bool:
    return events.indices(n_events) == (0, n_events, 1)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    # as numpy's quantile interpolation, for consistency with np.quantile
    diff = b - a
    return np.where(t >= 0.5, b - diff * (1.0 - t), a + diff * t)


class FullStore(EventStore):
    """Keeps every event's value."""

    def __init__(self, n_events: int):
        self.n_events = n_events
        self._constant = 0.0
        self._values: Optional[np.ndarray] = None

    @property
    def constant(self) -> float:
        return self._constant

    def add(self, events: slice, values: np.ndarray | float) -> None:
        values = np.asarray(values, dtype=float)
        if values.ndim == 0 and _covers_all(events, self.n_events):
            self._constant += float(values)
            return
        if self._values is None:
            self._values = np.zeros(self.n_events, dtype=STORE_DTYPE)
        self._values[events] += values

    def event_values(self) -> np.ndarray:
        if self._values is None:
            return np.array(self._constant)
        return self._constant + self._values.astype(np.float64)

    def quantiles(self, q: np.ndarray) -> np.ndarray:
        return np.quantile(self.event_values(), q)

    def mean(self) -> float:
        return float(np.mean(self.event_values()))

    def semi_standard_deviation(self) -> tuple[float, bool]:
        v = self.event_values()
        # upside semi-variance taken over all events (not only those above the mean),
        # consistent with ImpactDistrib.semi_standard_deviation
        return float(
            np.sqrt(np.mean(np.square(np.maximum(v - np.mean(v), 0.0))))
        ), False


class TailStore(EventStore):
    """Keeps the largest per-event values (at most `tail_size` of them), their running
    sum and the (cross-event) constant.
    Values that vary by event must be non-negative (e.g. losses); a value for every event
    (the constant) may take any sign.

    Quantiles at or above the quantile the tail size was chosen for are exact. The mean is
    exact. The semi-standard deviation needs every value above the mean: it is exact if no
    positive value was discarded, or if the smallest value kept is no greater than the
    mean (in particular when losses are sparse); otherwise it is approximate, a lower bound
    that ignores discarded values."""

    def __init__(self, n_events: int, tail_size: int):
        self.n_events = n_events
        self.tail_size = tail_size
        self._constant = 0.0
        self._total = 0.0  # sum of per-event values
        # largest positive per-event values, unordered, in _buffer[:_count]; the buffer
        # grows (doubling) to at most twice the tail size, so is small for sparse values
        self._buffer = np.empty(0, dtype=STORE_DTYPE)
        self._count = 0
        self._n_discarded = 0  # positive per-event values not kept
        self._threshold = 0.0  # once full, only values above this can enter the tail
        self._sorted: Optional[np.ndarray] = None  # descending, once summarised

    @property
    def constant(self) -> float:
        return self._constant

    def add(self, events: slice, values: np.ndarray | float) -> None:
        values = np.asarray(values, dtype=float)
        if values.ndim == 0:
            if _covers_all(events, self.n_events):
                self._constant += float(values)
            else:
                self._add_repeated(
                    float(values), len(range(*events.indices(self.n_events)))
                )
            return
        if values.size == 0:
            return
        if values.min() < 0.0:
            raise ValueError("TailStore requires non-negative per-event values.")
        self._total += float(np.sum(values))
        candidates = values[values > self._threshold]
        self._n_discarded += int(np.count_nonzero(values)) - candidates.size
        if candidates.size > 0:
            self._append(candidates)

    def _add_repeated(self, value: float, n: int) -> None:
        """The same value in each of n events (but not every event): each is still a
        separate per-event value, but at most tail_size copies can be kept."""
        if value < 0.0:
            raise ValueError("TailStore requires non-negative per-event values.")
        if n == 0 or value == 0.0:
            return
        self._total += value * n
        if value <= self._threshold:
            self._n_discarded += n
            return
        n_kept = min(n, self.tail_size)
        self._n_discarded += n - n_kept
        self._append(np.full(n_kept, value, dtype=STORE_DTYPE))

    def _append(self, candidates: np.ndarray) -> None:
        self._sorted = None
        capacity = 2 * self.tail_size
        if self._count + candidates.size > capacity:
            # make room: keep only the largest values (partitioning is amortised, as at
            # least another tail size of values must arrive before the next trim)
            self._trim()
            n_candidates = candidates.size
            candidates = candidates[candidates > self._threshold]
            self._n_discarded += n_candidates - candidates.size
            if candidates.size > self.tail_size:
                self._n_discarded += candidates.size - self.tail_size
                candidates = np.partition(candidates, candidates.size - self.tail_size)[
                    -self.tail_size :
                ]
        needed = self._count + candidates.size
        if needed > self._buffer.size:
            grown = np.empty(
                min(capacity, max(needed, 2 * self._buffer.size, 64)), dtype=STORE_DTYPE
            )
            grown[: self._count] = self._buffer[: self._count]
            self._buffer = grown
        self._buffer[self._count : needed] = candidates
        self._count = needed

    def _trim(self) -> None:
        """Keep only the largest tail size values, in place."""
        if self._count > self.tail_size:
            used = self._buffer[: self._count]
            used.partition(self._count - self.tail_size)
            self._buffer[: self.tail_size] = used[self._count - self.tail_size :].copy()
            self._n_discarded += self._count - self.tail_size
            self._count = self.tail_size
            self._threshold = float(self._buffer[: self.tail_size].min())

    def _descending(self) -> np.ndarray:
        if self._sorted is None:
            self._trim()
            self._sorted = np.sort(self._buffer[: self._count])[::-1].astype(np.float64)
        return self._sorted

    def event_values(self) -> None:
        return None

    def quantiles(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        n = self.n_events
        top = self._descending()
        index = (n - 1) * q
        lower = np.floor(index).astype(int)
        upper = np.minimum(lower + 1, n - 1)
        # descending position of each ascending position; positions beyond the values
        # kept are zero, unless positive values were discarded
        desc_lower, desc_upper = n - 1 - lower, n - 1 - upper
        if self._n_discarded > 0 and np.any(desc_lower >= top.size):
            raise ValueError("Quantile below the range the tail size was chosen for.")
        padded = np.concatenate([top, [0.0]])
        a = padded[np.minimum(desc_lower, top.size)]
        b = padded[np.minimum(desc_upper, top.size)]
        return self._constant + _lerp(a, b, index - lower)

    def mean(self) -> float:
        return self._constant + self._total / self.n_events

    def semi_standard_deviation(self) -> tuple[float, bool]:
        top = self._descending()
        mean = self._total / self.n_events  # of per-event values; the constant cancels
        above = top[top > mean]
        semi_std = float(np.sqrt(np.sum(np.square(above - mean)) / self.n_events))
        # values not kept are zeros (never above the mean, as values are non-negative)
        # or discarded values no greater than the smallest value kept
        exact = self._n_discarded == 0 or (top.size > 0 and top[-1] <= mean)
        return semi_std, not exact
