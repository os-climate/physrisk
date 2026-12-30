"""Portfolio aggregation keeping only the largest per-event losses (the default) must give the
same results as keeping every event's loss; portfolio scores, accumulated batch by batch,
the same as scores calculated from every event's values."""

import numpy as np
import pytest

from physrisk.kernel.assets import Asset
from physrisk.kernel.financial_model import DefaultFinancialModel
from physrisk.kernel.hazards import ChronicHeat, Drought, RiverineInundation, Wind
from physrisk.kernel.impact import AssetImpactResult, ImpactKey
from physrisk.kernel.impact_aggregator import (
    aggregate_impacts,
    aggregate_impacts_with_measures,
)
from physrisk.kernel.impact_distrib import ImpactDistrib, ImpactType
from physrisk.kernel.insurance_model import SectoralInsuranceData
from physrisk.kernel.risk import QuantityType, RiskQuantityKey
from physrisk.risk_models.portfolio_risk_model import (
    CompanyRiskMeasureCalculator,
    _ScoreAccumulator,
)
from tests.risk_models.test_portfolio_models import TestFinancialDataProvider

SCENARIO, YEAR = "ssp585", 2050
# not a multiple of the batch size: the last batch is shorter
N_EVENTS, BATCH_SZ = 4950, 700
# per-event values are stored as float32
RTOL = 1e-6


def _portfolio(n_assets: int, n_groups: int, negative_chronic: bool):
    """Small portfolios mixing assets with acute impacts only, chronic only, both and
    neither; chronic impacts (future minus historical) can exceed the revenue cap and,
    optionally, be negative."""
    rng = np.random.default_rng(1)
    impacts = {}
    for i in range(n_assets):
        asset = Asset(
            id=f"a{i}", latitude=0.0, longitude=0.0, aggregation_id=f"g{i % n_groups}"
        )
        kind = i % 4  # 0 acute only, 1 chronic only, 2 both, 3 neither
        for hazard in (RiverineInundation, Wind):
            acute = kind in (0, 2)
            edges = np.array([0.1, 0.4, 0.9]) if acute else np.array([0.0, 0.0])
            probs = np.array([0.02, 0.01]) if acute else np.array([0.0])
            impacts[ImpactKey(asset, hazard, SCENARIO, YEAR)] = [
                AssetImpactResult(impact=ImpactDistrib(hazard, edges, probs, ""))
            ]
        if kind in (1, 2):
            for chronic_hazard in (ChronicHeat, Drought):
                for scenario, year in ((SCENARIO, YEAR), ("historical", None)):
                    future = scenario == SCENARIO
                    frac = rng.uniform(0.0, 1.5) if future or negative_chronic else 0.0
                    impacts[ImpactKey(asset, chronic_hazard, scenario, year)] = [
                        AssetImpactResult(
                            impact=ImpactDistrib(
                                chronic_hazard,
                                np.array([frac, frac]),
                                np.array([1.0]),
                                "",
                                impact_type=ImpactType.disruption,
                            )
                        )
                    ]
    return impacts


def _insurance(asset, hazard_type, impact_type):
    return SectoralInsuranceData(uptake=0.5, deductable=0.05, limit=0.7)


FINANCIAL_MODEL = DefaultFinancialModel(
    data_provider=TestFinancialDataProvider(), downtime_config=[]
)


def test_tail_matches_full():
    impacts = _portfolio(n_assets=200, n_groups=20, negative_chronic=True)
    results = {
        retain: aggregate_impacts(
            impacts,
            FINANCIAL_MODEL,
            SCENARIO,
            YEAR,
            n_events=N_EVENTS,
            event_batch_sz=BATCH_SZ,
            insurance_provider=_insurance,
            retain_event_values=retain,
        )
        for retain in (False, True)
    }
    tail, full = results[False], results[True]
    assert tail.keys() == full.keys()
    n_portfolio = 0
    for key, full_quantity in full.items():
        tail_quantity = tail[key]
        if key.asset is not None:
            continue  # asset-level results are analytic, the same either way
        n_portfolio += 1
        np.testing.assert_allclose(
            tail_quantity.exceedance_curve.values,
            full_quantity.exceedance_curve.values,
            rtol=RTOL,
            atol=1e-12,
        )
        assert tail_quantity.mean == pytest.approx(
            full_quantity.mean, rel=RTOL, abs=1e-12
        )
        if tail_quantity.semi_standard_deviation_approximate:
            assert (
                tail_quantity.semi_standard_deviation
                <= full_quantity.semi_standard_deviation * (1 + RTOL) + 1e-12
            )
        else:
            assert tail_quantity.semi_standard_deviation == pytest.approx(
                full_quantity.semi_standard_deviation, rel=RTOL, abs=1e-12
            )
        assert not full_quantity.semi_standard_deviation_approximate
        assert tail_quantity.values is None
        if key.hazard_type is None:
            assert full_quantity.values is not None
    assert n_portfolio > 0
    # the test covers negative chronic impacts (future below historical)
    assert any(
        q.mean < 0
        for k, q in full.items()
        if k.asset is None and k.hazard_type in (ChronicHeat, Drought)
    )


def test_scores_match_scores_from_every_event():
    impacts = _portfolio(n_assets=200, n_groups=20, negative_chronic=False)
    with_measures = aggregate_impacts_with_measures(
        impacts,
        FINANCIAL_MODEL,
        SCENARIO,
        YEAR,
        n_events=N_EVENTS,
        event_batch_sz=BATCH_SZ,
        insurance_provider=_insurance,
        retain_event_values=True,
        measure_factory=lambda aggregation_id, mitigated, n_events: _ScoreAccumulator(
            n_events
        ),
    )
    quantities, scores = with_measures
    groups = {f"g{i}" for i in range(20)}
    assert set(scores.keys()) == {(g, m) for g in groups for m in (False, True)}
    for (group, mitigated), score in scores.items():
        damage, revenue_loss, costs_increase = (
            quantities[
                RiskQuantityKey(quantity=qt, aggregation_id=group, mitigated=mitigated)
            ].values
            for qt in (
                QuantityType.DAMAGE,
                QuantityType.REVENUE_LOSS,
                QuantityType.COSTS_INCREASE,
            )
        )
        expected = CompanyRiskMeasureCalculator.calculate_scores(
            damage, revenue_loss, costs_increase
        )
        assert score == pytest.approx(expected, rel=RTOL, abs=1e-12)
    # some portfolios have only chronic impacts (constant scores), others acute
    assert len({round(s, 6) for s in scores.values()}) > 1
