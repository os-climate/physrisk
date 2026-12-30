"""Tests of per-event value stores: TailStore, which keeps only the largest values, must give
the same summary statistics as FullStore, which keeps every value."""

import numpy as np
import pytest

from physrisk.kernel.event_stores import FullStore, TailStore, tail_size

# per-event values are stored as float32
RTOL = 1e-6
QUANTILES = 1.0 - 1.0 / np.array([10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0])


@pytest.mark.parametrize("n", [1, 2, 9, 10, 11, 999, 1000, 50000])
@pytest.mark.parametrize("q", [0.5, 0.9, 0.99, 0.999])
def test_tail_size_sufficient(n, q):
    # quantiles at or above q of random data are unchanged if only the largest
    # tail_size values are kept and the others set to the smallest of those kept
    rng = np.random.default_rng(n)
    values = rng.random(n)
    k = tail_size(n, q)
    kept = np.sort(values)[::-1][:k]
    replaced = np.concatenate([kept, np.full(n - k, kept[-1])])
    qs = np.linspace(q, 1.0, 7)
    np.testing.assert_array_equal(np.quantile(replaced, qs), np.quantile(values, qs))


def _fill(stores, n, rng, density, constant, batch_sizes):
    for store in stores:
        store.add(slice(None), constant)
    start = 0
    for size in batch_sizes:
        stop = min(start + size, n)
        values = np.where(
            rng.random(stop - start) < density, rng.exponential(size=stop - start), 0.0
        )
        for store in stores:
            store.add(slice(start, stop), values)
        start = stop
    assert start == n


@pytest.mark.parametrize("density", [0.0, 0.01, 0.08, 0.5, 1.0])
@pytest.mark.parametrize(
    "batch_sizes",
    [
        [700] * 7 + [100],
        [5000],
        [37] * 135 + [5],
    ],  # incl. one batch overflowing the tail
)
def test_tail_store_matches_full_store(density, batch_sizes):
    n = 5000
    rng = np.random.default_rng(1)
    full = FullStore(n)
    tail = TailStore(n, tail_size(n, QUANTILES.min()))
    _fill([full, tail], n, rng, density, constant=0.3, batch_sizes=batch_sizes)

    np.testing.assert_allclose(
        tail.quantiles(QUANTILES), full.quantiles(QUANTILES), rtol=RTOL
    )
    assert tail.mean() == pytest.approx(full.mean(), rel=RTOL)
    full_semi_std, _ = full.semi_standard_deviation()
    tail_semi_std, approximate = tail.semi_standard_deviation()
    # sparse: every non-zero value is kept, so exact
    assert approximate == (density * n > tail.tail_size)
    if approximate:
        # the smallest value kept is above the mean: a lower bound
        assert tail_semi_std <= full_semi_std
        assert tail_semi_std == pytest.approx(full_semi_std, rel=0.1)
    else:
        assert tail_semi_std == pytest.approx(full_semi_std, rel=RTOL)
    assert tail.event_values() is None
    assert full.event_values().shape == (n,)


def test_tail_store_exact_when_mean_above_tail():
    # many positive values discarded, but all below the mean: semi-std is still exact
    n = 1000
    full, tail = FullStore(n), TailStore(n, tail_size(n, 0.9))
    values = np.full(n, 1.0)
    values[:5] = 1000.0
    for store in (full, tail):
        store.add(slice(0, n), values)
    semi_std, approximate = tail.semi_standard_deviation()
    assert not approximate
    assert semi_std == pytest.approx(full.semi_standard_deviation()[0], rel=RTOL)


def test_constant_only():
    n = 100
    for store in (FullStore(n), TailStore(n, tail_size(n, 0.9))):
        store.add(slice(None), 2.0)
        store.add(slice(0, n), np.array(0.5))  # 0-d over every event: a constant
        assert store.constant == 2.5
        np.testing.assert_array_equal(store.quantiles(QUANTILES), 2.5)
        assert store.mean() == 2.5
        assert store.semi_standard_deviation() == (0.0, False)


def test_tail_store_partial_scalar_and_negative_values():
    n = 10
    full, tail = FullStore(n), TailStore(n, n)
    for store in (full, tail):
        store.add(slice(0, 4), np.array(3.0))  # 0-d over part of the events
    np.testing.assert_allclose(
        tail.quantiles(QUANTILES), full.quantiles(QUANTILES), rtol=RTOL
    )
    assert tail.mean() == full.mean() == 1.2
    with pytest.raises(ValueError):
        tail.add(slice(4, 6), np.array([1.0, -1.0]))


def test_tail_store_partial_scalar_beyond_tail():
    # a 0-d value over more events than the tail holds keeps only tail_size copies
    n = 1000
    full, tail = FullStore(n), TailStore(n, tail_size(n, 0.9))
    for store in (full, tail):
        store.add(slice(0, 300), np.array(2.0))
        store.add(slice(300, 400), np.array(0.0))
        store.add(slice(400, 1000), np.linspace(0.0, 5.0, 600))
        store.add(slice(1000, 1000), np.array(1.0))  # empty slice
    q = np.array([0.9, 0.95, 0.99])
    np.testing.assert_allclose(tail.quantiles(q), full.quantiles(q), rtol=RTOL)
    assert tail.mean() == pytest.approx(full.mean(), rel=RTOL)
    assert tail.tail_size < 300
