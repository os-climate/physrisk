"""Regression tests for portfolio capping when only some assets have acute impacts.

Assets without acute impacts have event-invariant losses (zero, or a capped chronic
revenue loss), which are aggregated once rather than per event batch. These tests check
that such assets still create portfolio keys, are recorded as contributors and, for
chronic-only assets, contribute the capped constant to every event.
"""

from collections import defaultdict

import numpy as np
import pytest

from physrisk.kernel import impact_aggregator as ia
from physrisk.kernel.assets import Asset
from physrisk.kernel.financial_model import DefaultFinancialModel
from physrisk.kernel.hazards import ChronicHeat, RiverineInundation
from physrisk.kernel.impact import AssetImpactResult, ImpactKey
from physrisk.kernel.impact_distrib import ImpactDistrib, ImpactType
from physrisk.kernel.insurance_model import SectoralInsuranceData
from physrisk.kernel.risk import QuantityType, RiskQuantityKey
from physrisk.risk_models.portfolio_risk_model import CompanyRiskMeasureCalculator
from tests.risk_models.test_portfolio_models import TestFinancialDataProvider

SCENARIO, YEAR = "ssp585", 2050
N_EVENTS, BATCH_SZ = 384, 128
REVENUE = 200.0  # from TestFinancialDataProvider


def _acute(asset: Asset, edges, probs):
    return ImpactKey(asset, RiverineInundation, SCENARIO, YEAR), [
        AssetImpactResult(
            impact=ImpactDistrib(
                RiverineInundation, np.array(edges), np.array(probs), ""
            )
        )
    ]


def _chronic(asset: Asset, frac: float):
    return ImpactKey(asset, ChronicHeat, SCENARIO, YEAR), [
        AssetImpactResult(
            impact=ImpactDistrib(
                ChronicHeat,
                np.array([frac, frac]),
                np.array([1.0]),
                "",
                impact_type=ImpactType.disruption,
            )
        )
    ]


@pytest.mark.parametrize("retain_event_values", [False, True])
def test_assets_without_acute_impacts_aggregated_once(retain_event_values, monkeypatch):
    active = Asset(id="active", latitude=0.0, longitude=0.0, aggregation_id="a")
    inactive = Asset(id="inactive", latitude=0.0, longitude=0.0, aggregation_id="a")
    other = Asset(id="other", latitude=0.0, longitude=0.0, aggregation_id="b")
    # chronic-only assets: one below and one above the revenue cap
    chronic_low = Asset(
        id="chronic_low", latitude=0.0, longitude=0.0, aggregation_id="c"
    )
    chronic_high = Asset(
        id="chronic_high", latitude=0.0, longitude=0.0, aggregation_id="d"
    )

    impacts = dict(
        [
            _acute(active, [0.0, 0.5], [0.4]),
            _acute(inactive, [0.0, 0.0], [0.0]),
            _acute(other, [0.0, 0.0], [0.0]),
            _chronic(chronic_low, 0.25),
            _chronic(chronic_high, 1.5),
        ]
    )

    calls = 0

    def insurance(asset, hazard_type, impact_type):
        nonlocal calls
        calls += 1
        return SectoralInsuranceData(uptake=0.5, deductable=0.05, limit=0.7)

    pools: dict[bool, dict] = {}
    contributions: dict[bool, dict] = defaultdict(dict)
    original_results = ia._SimulationAggregators.results

    def capture(self, mitigated):
        pools[mitigated] = {
            k: store.event_values() for k, store in self.portfolio_total.stores.items()
        }
        contributions[mitigated].update(self.portfolio_total.aggregation_pool_contribs)
        return original_results(self, mitigated)

    monkeypatch.setattr(ia._SimulationAggregators, "results", capture)
    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )
    result = ia.aggregate_impacts(
        impacts,
        financial_model,
        SCENARIO,
        YEAR,
        n_events=N_EVENTS,
        event_batch_sz=BATCH_SZ,
        insurance_provider=insurance,
        retain_event_values=retain_event_values,
    )
    # insurance is only drawn for the one acute asset: two quantities per batch
    assert calls == 2 * (N_EVENTS // BATCH_SZ)

    expected_constant = {
        "b": dict.fromkeys(QuantityType, 0.0),
        "c": {QuantityType.REVENUE_LOSS: 0.25 * REVENUE},
        "d": {QuantityType.REVENUE_LOSS: REVENUE},  # 1.5 * REVENUE capped
    }
    members = {"a": (active, inactive), "b": (other,)}
    members.update({"c": (chronic_low,), "d": (chronic_high,)})

    for mitigated in (False, True):
        for quantity in (
            QuantityType.DAMAGE,
            QuantityType.REVENUE_LOSS,
            QuantityType.COSTS_INCREASE,
        ):
            for group, assets in members.items():
                key = RiskQuantityKey(quantity=quantity, aggregation_id=group)
                # zero-loss groups still produce results
                assert key._replace(mitigated=mitigated) in result
                # every asset is recorded as a contributor, including zero-loss ones
                for asset in assets:
                    assert (
                        ia.ContributionKey(asset_id=asset.id, quantity=quantity)
                        in contributions[mitigated][key]
                    )
                # event-invariant groups have the same (capped) value in every event,
                # held (if event values are retained) as a scalar rather than an array
                if group in expected_constant:
                    expected = expected_constant[group].get(quantity, 0.0)
                    if retain_event_values:
                        assert pools[mitigated][key].shape == ()
                        assert pools[mitigated][key] == expected
                    else:
                        assert pools[mitigated][key] is None
                    quantity_result = result[key._replace(mitigated=mitigated)]
                    fraction = (
                        expected / REVENUE
                        if quantity == QuantityType.REVENUE_LOSS
                        else expected
                    )
                    assert quantity_result.mean == pytest.approx(fraction)
                    np.testing.assert_allclose(
                        quantity_result.exceedance_curve.values, fraction
                    )
                    assert quantity_result.semi_standard_deviation == 0.0
            # the acute asset's losses vary by event
            key = RiskQuantityKey(quantity=QuantityType.DAMAGE, aggregation_id="a")
            assert result[key._replace(mitigated=mitigated)].mean > 0
            if retain_event_values:
                assert pools[mitigated][key].shape == (N_EVENTS,)

    # chronic by-hazard results are the same in every event: held as scalars
    key = RiskQuantityKey(
        quantity=QuantityType.REVENUE_LOSS, hazard_type=ChronicHeat, aggregation_id="d"
    )
    assert result[key].values is None  # by-hazard values are not returned
    assert result[key].mean == pytest.approx(1.5)  # uncapped by-hazard value


def test_scores_with_scalar_values():
    scores = CompanyRiskMeasureCalculator.calculate_scores
    varying = np.linspace(0.0, 0.3, 100)
    expected = scores(varying, np.full(100, 0.05), np.zeros(100))
    assert scores(varying, np.array(0.05), np.array(0.0)) == expected
    assert scores(np.array(0.1), np.array(0.05), np.array(0.0)) == scores(
        np.full(3, 0.1), np.full(3, 0.05), np.zeros(3)
    )
