"""Regression tests for sparse portfolio cap aggregation."""

from collections import defaultdict

import numpy as np
import pytest

from physrisk.kernel import impact_aggregator as ia
from physrisk.kernel.assets import Asset
from physrisk.kernel.financial_model import DefaultFinancialModel
from physrisk.kernel.hazards import RiverineInundation
from physrisk.kernel.impact import AssetImpactResult, ImpactKey
from physrisk.kernel.impact_distrib import ImpactDistrib
from physrisk.kernel.insurance_model import SectoralInsuranceData
from physrisk.kernel.risk import QuantityType, RiskQuantityKey
from tests.risk_models.test_portfolio_models import TestFinancialDataProvider


@pytest.mark.parametrize("change", ["none", "new_group", "existing_group", "id"])
def test_sparse_portfolio_cap_preserves_zero_losses_and_contributors(
    change, monkeypatch
):
    active = Asset(id="active", latitude=0.0, longitude=0.0, aggregation_id="a")
    inactive = Asset(id="inactive", latitude=0.0, longitude=0.0, aggregation_id="a")
    other = Asset(id="other", latitude=0.0, longitude=0.0, aggregation_id="b")
    impacts = {}
    for asset in (active, inactive, other):
        edges = np.array([0.0, 0.5]) if asset is active else np.array([0.0, 0.0])
        probs = np.array([0.4]) if asset is active else np.array([0.0])
        impacts[
            ImpactKey(
                asset=asset,
                hazard_type=RiverineInundation,
                scenario="historical",
                key_year=None,
            )
        ] = [
            AssetImpactResult(
                impact=ImpactDistrib(RiverineInundation, edges, probs, "")
            )
        ]

    calls = 0

    def insurance(asset, hazard_type, impact_type):
        nonlocal calls
        calls += 1
        # One active asset and two quantities per batch. Change metadata
        # in the second batch, after the first batch established the cap plan.
        if calls == 3:
            if change == "new_group":
                inactive.aggregation_id = "new"
            elif change == "existing_group":
                inactive.aggregation_id = "b"
            elif change == "id":
                inactive.id = "renamed"
        return SectoralInsuranceData(uptake=0.5, deductable=0.05, limit=0.7)

    contributions = defaultdict(dict)
    original_results = ia._SimulationAggregators.results

    def capture(self, mitigated):
        contributions[mitigated].update(self.portfolio.aggregation_pool_contribs)
        return original_results(self, mitigated)

    monkeypatch.setattr(ia._SimulationAggregators, "results", capture)
    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )
    result = ia.aggregate_impacts(
        impacts,
        financial_model,
        "historical",
        None,
        n_events=384,
        event_batch_sz=128,
        insurance_provider=insurance,
    )
    assert calls == 6
    for mitigated in (False, True):
        for quantity in (
            QuantityType.DAMAGE,
            QuantityType.REVENUE_LOSS,
            QuantityType.COSTS_INCREASE,
        ):
            for group in ("a", "b"):
                assert (
                    RiskQuantityKey(
                        quantity=quantity, aggregation_id=group, mitigated=mitigated
                    )
                    in result
                )
            group = inactive.aggregation_id
            key = RiskQuantityKey(quantity=quantity, aggregation_id=group)
            assert (
                ia.ContributionKey(asset_id=inactive.id, quantity=quantity)
                in contributions[mitigated][key]
            )
            if group != "a":
                np.testing.assert_array_equal(
                    result[key._replace(mitigated=mitigated)].values,
                    np.zeros(384),
                )
