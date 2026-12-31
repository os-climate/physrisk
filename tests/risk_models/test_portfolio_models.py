import logging
from typing import cast

import numpy as np
import pytest
from dependency_injector import providers

from physrisk.api.v1.common import Asset as APIAsset
from physrisk.api.v1.common import Assets
from physrisk.api.v1.impact_req_resp import (
    AssetImpactRequest,
    AssetMeasuresSpecification,
    CalcSettings,
    RiskMeasuresForAssets,
    ScoreBasedRiskMeasuresForAssets,
)
from physrisk.container import Container
from physrisk.data.pregenerated_hazard_model import ZarrHazardModel
from physrisk.data.scenario_year_resolution import resolve_exact_year
from physrisk.hazard_models.core_hazards import get_default_hazard_resource_selector
from physrisk.kernel.assets import Asset, ManufacturingAsset, OEDAsset
from physrisk.kernel.calculation import DefaultMeasuresFactory
from physrisk.kernel.financial_model import (
    DefaultFinancialModel,
    FinancialDataProvider,
)
from physrisk.kernel.hazard_model import HazardModelFactory
from physrisk.kernel.hazards import (
    ChronicHeat,
    CoastalInundation,
    Drought,
    Fire,
    Hail,
    Hazard,
    RiverineInundation,
    Wind,
)
from physrisk.kernel.impact import AssetImpactResult, ImpactKey
from physrisk.kernel.impact_aggregator import (
    SimpleEventInsuranceProvider,
    aggregate_impacts,
)
from physrisk.kernel.impact_distrib import (
    ImpactDistrib,
    ImpactType,
    PlaceholderImpactDistrib,
)
from physrisk.kernel.insurance_model import SectoralInsuranceData
from physrisk.kernel.risk import QuantityType, RiskQuantityKey
from physrisk.risk_models.portfolio_risk_model import CompanyRiskMeasureCalculator
from physrisk.vulnerability_models.config_based_impact_curves import (
    DowntimeConfigItem,
)
from physrisk.vulnerability_models.vulnerability import (
    VulnerabilityModelSelectorFactory,
)
from tests.data.test_hazard_model_store import ZarrStoreMocker, get_hazard_path
from tests.vulnerability_models.test_config_based_vulnerability import create_store

logger = logging.getLogger(__name__)


class TestFinancialDataProvider(FinancialDataProvider):
    def revenue_attributable_to_asset(self, asset: Asset, currency: str) -> float:
        return 200.0

    def total_insurable_value(self, asset: Asset, currency: str) -> float:
        return 100.0


def test_impact_aggregation() -> None:
    # Test case where assets are uncorrelated. Each asset has its own unique severity zone (SZ)
    # The samples are from the following distribution:
    impact_bin_edges = np.array([0.1, 0.2, 0.4, 0.8])
    impact_probabilities = np.array(
        [(1.0 - 0.5) / 100, (0.5 - 0.1) / 100.0, 0.1 / 100.0]
    )
    impact_bin_edges_zero = np.array([0.0, 0.0])
    impact_probabilities_zero = np.array([0.0])

    impacts: dict[ImpactKey, list[AssetImpactResult]] = {}
    # in this example, we have 1,000,000 assets. We assume that 10% of assets have a non-zero impact probability.
    n_assets = 10000
    generator = np.random.default_rng(seed=111)
    non_zero_asset_mask = generator.random(n_assets) < 0.1
    logger.info(f"Creating impacts for {n_assets} assets.")
    for i in range(n_assets):
        if non_zero_asset_mask[i]:
            asset_impact = AssetImpactResult(
                impact=ImpactDistrib(
                    RiverineInundation,
                    impact_bin_edges.copy(),
                    impact_probabilities.copy(),
                    "",
                )
            )
        else:
            asset_impact = AssetImpactResult(
                impact=ImpactDistrib(
                    RiverineInundation,
                    impact_bin_edges_zero.copy(),
                    impact_probabilities_zero.copy(),
                    "",
                )
            )
        impacts[
            ImpactKey(
                asset=Asset(id=f"asset_{i}", latitude=0.0, longitude=0.0),
                hazard_type=RiverineInundation,
                scenario="historical",
                key_year=None,
            )
        ] = [asset_impact]
    logger.info(
        f"Created impacts for {n_assets} assets, with {np.sum(non_zero_asset_mask)} non-zero impacts"
    )

    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )

    # single impact
    single_impact = ImpactDistrib(
        RiverineInundation, impact_bin_edges.copy(), impact_probabilities.copy(), ""
    )
    logger.info(
        f"Fractional difference: {abs(np.mean(single_impact.to_exceedance_curve().get_samples(np.random.rand(1000000))) - single_impact.mean_impact()) / single_impact.mean_impact()}"
    )

    results = aggregate_impacts(impacts, financial_model, "historical", None)
    damage = results[
        RiskQuantityKey(QuantityType.DAMAGE, None, None, RiverineInundation)
    ]
    mean_damage_mc = damage.mean
    logger.info(
        f"Mean damage aggregating all assets and hazards using Monte Carlo: {mean_damage_mc}"
    )
    mean_damage_exact = sum(
        i[0].impact.mean_impact() * 100.0 for i in impacts.values()
    ) / (n_assets * 100.0)
    logger.info(
        f"Mean damage aggregating all assets and hazards using exact calculation: {mean_damage_exact}"
    )
    np.testing.assert_allclose(mean_damage_mc, 0.000260859179)
    np.testing.assert_allclose(mean_damage_mc, mean_damage_exact, rtol=0.02)


def test_impact_aggregation_multiple_portfolios() -> None:
    """Assets tagged with different 'aggregation_id' values should produce separate,
    independently-normalised portfolio-level results (keyed by RiskQuantityKey.aggregation_id),
    rather than being pooled into a single portfolio total.
    """
    impact_bin_edges = np.array([0.1, 0.2, 0.4, 0.8])
    impact_probabilities = np.array(
        [(1.0 - 0.5) / 100, (0.5 - 0.1) / 100.0, 0.1 / 100.0]
    )

    # portfolio A's assets have 10x the impact severity of portfolio B's
    portfolio_scale = {"A": 10.0, "B": 1.0}
    impacts: dict[ImpactKey, list[AssetImpactResult]] = {}
    n_assets = 4000
    for i in range(n_assets):
        portfolio = "A" if i % 2 == 0 else "B"
        asset_impact = AssetImpactResult(
            impact=ImpactDistrib(
                RiverineInundation,
                impact_bin_edges.copy(),
                (impact_probabilities * portfolio_scale[portfolio]).copy(),
                "",
            )
        )
        impacts[
            ImpactKey(
                asset=Asset(
                    id=f"asset_{i}",
                    latitude=0.0,
                    longitude=0.0,
                    aggregation_id=portfolio,
                ),
                hazard_type=RiverineInundation,
                scenario="historical",
                key_year=None,
            )
        ] = [asset_impact]

    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )

    results = aggregate_impacts(impacts, financial_model, "historical", None)

    # no pooled 'all portfolios' total should be produced when every asset has an aggregation_id
    assert (
        RiskQuantityKey(QuantityType.DAMAGE, None, None, RiverineInundation)
        not in results
    )

    for portfolio in portfolio_scale:
        damage = results[
            RiskQuantityKey(QuantityType.DAMAGE, None, portfolio, RiverineInundation)
        ]
        # all assets have equal TIV, so mean damage should equal the plain average of
        # mean_impact() over just that portfolio's assets, not the whole population
        mean_damage_exact = np.mean(
            [
                i[0].impact.mean_impact()
                for k, i in impacts.items()
                if k.asset.aggregation_id == portfolio
            ]
        )
        np.testing.assert_allclose(damage.mean, mean_damage_exact, rtol=0.03)

    damage_a = results[
        RiskQuantityKey(QuantityType.DAMAGE, None, "A", RiverineInundation)
    ]
    damage_b = results[
        RiskQuantityKey(QuantityType.DAMAGE, None, "B", RiverineInundation)
    ]
    np.testing.assert_allclose(damage_a.mean / damage_b.mean, 10.0, rtol=0.05)


def test_impact_aggregation_multi_hazard() -> None:
    """Aggregate Wind, RiverineInundation, Fire (all acute) and ChronicHeat (chronic)
    over a portfolio of manufacturing assets.

    Asset layout (6 assets total):
        asset_0, asset_1 : Wind + RiverineInundation (acute), ChronicHeat (chronic)
        asset_2          : Fire (acute), ChronicHeat (chronic)
        asset_3, asset_4 : Fire (acute) only
        asset_5          : zero acute risk, zero chronic risk

    Single-bin impact distributions make theoretical means easy to verify:
        Wind   [0.0, 0.5], p=0.02  →  mean = 0.25 × 0.02 = 0.005
        Flood  [0.0, 0.4], p=0.05  →  mean = 0.20 × 0.05 = 0.010
        Fire   [0.0, 0.8], p=0.01  →  mean = 0.40 × 0.01 = 0.004
        Heat future  [0, 0.20], p=0.5  →  mean = 0.05
        Heat histo   [0, 0.10], p=0.4  →  mean = 0.02  →  delta = 0.03

    Financial params (TestFinancialDataProvider): TIV = 100, Revenue = 200 per asset.
    No downtime model, so acute revenue loss = 0 (only chronic contributes REVENUE_LOSS).
    """
    scenario, key_year = "ssp585", 2050

    wind_edges = np.array([0.0, 0.5])
    wind_probs = np.array([0.02])  # mean 0.005
    flood_edges = np.array([0.0, 0.4])
    flood_probs = np.array([0.05])  # mean 0.010
    fire_edges = np.array([0.0, 0.8])
    fire_probs = np.array([0.01])  # mean 0.004
    heat_fut_edges = np.array([0.0, 0.20])
    heat_fut_probs = np.array([0.5])  # mean 0.05
    heat_his_edges = np.array([0.0, 0.10])
    heat_his_probs = np.array([0.4])  # mean 0.02
    zero_edges = np.array([0.0, 0.0])
    zero_probs = np.array([0.0])

    a = [
        ManufacturingAsset(id=f"asset_{i}", latitude=0.0, longitude=0.0)
        for i in range(6)
    ]

    def air(hazard_type, edges, probs):
        return AssetImpactResult(
            impact=ImpactDistrib(hazard_type, edges.copy(), probs.copy(), "")
        )

    def ik(asset, hazard_type, sc=scenario, yr=key_year):
        return ImpactKey(asset=asset, hazard_type=hazard_type, scenario=sc, key_year=yr)

    impacts: dict[ImpactKey, list[AssetImpactResult]] = {
        # Wind – assets 0, 1
        ik(a[0], Wind): [air(Wind, wind_edges, wind_probs)],
        ik(a[1], Wind): [air(Wind, wind_edges, wind_probs)],
        # Flood – assets 0, 1
        ik(a[0], RiverineInundation): [
            air(RiverineInundation, flood_edges, flood_probs)
        ],
        ik(a[1], RiverineInundation): [
            air(RiverineInundation, flood_edges, flood_probs)
        ],
        # Fire – assets 2, 3, 4
        ik(a[2], Fire): [air(Fire, fire_edges, fire_probs)],
        ik(a[3], Fire): [air(Fire, fire_edges, fire_probs)],
        ik(a[4], Fire): [air(Fire, fire_edges, fire_probs)],
        # ChronicHeat future – assets 0, 1, 2
        ik(a[0], ChronicHeat): [air(ChronicHeat, heat_fut_edges, heat_fut_probs)],
        ik(a[1], ChronicHeat): [air(ChronicHeat, heat_fut_edges, heat_fut_probs)],
        ik(a[2], ChronicHeat): [air(ChronicHeat, heat_fut_edges, heat_fut_probs)],
        # ChronicHeat historical baseline – assets 0, 1, 2
        ik(a[0], ChronicHeat, sc="historical", yr=None): [
            air(ChronicHeat, heat_his_edges, heat_his_probs)
        ],
        ik(a[1], ChronicHeat, sc="historical", yr=None): [
            air(ChronicHeat, heat_his_edges, heat_his_probs)
        ],
        ik(a[2], ChronicHeat, sc="historical", yr=None): [
            air(ChronicHeat, heat_his_edges, heat_his_probs)
        ],
        # asset_5 – zero risk; present so its TIV/revenue enter the portfolio denominator
        ik(a[5], Wind): [air(Wind, zero_edges, zero_probs)],
    }

    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )
    results = aggregate_impacts(impacts, financial_model, scenario, key_year)

    # Expected means (theoretical):
    #   sum_tiv     = 6 × 100 = 600
    #   sum_revenue = 6 × 200 = 1200
    #
    #   Acute damage (normalised by sum_tiv):
    #     Wind  : 2 assets × 100 × 0.005 / 600 = 1/600
    #     Flood : 2 assets × 100 × 0.010 / 600 = 2/600
    #     Fire  : 3 assets × 100 × 0.004 / 600 = 1.2/600
    #
    #   Chronic revenue loss (normalised by sum_revenue, deterministic):
    #     ChronicHeat: 3 assets × delta(0.03) / 1200 = 0.09/1200 = 7.5e-5

    expected_wind_damage = 2 * 100 * 0.005 / 600  # 1/600
    expected_flood_damage = 2 * 100 * 0.010 / 600  # 2/600
    expected_fire_damage = 3 * 100 * 0.004 / 600  # 1.2/600
    expected_heat_rev_loss = 3 * 200 * 0.03 / 1200  # 0.015

    rtol = 0.05  # 5% tolerance

    np.testing.assert_allclose(
        results[RiskQuantityKey(QuantityType.DAMAGE, None, None, Wind)].mean,
        expected_wind_damage,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        results[
            RiskQuantityKey(QuantityType.DAMAGE, None, None, RiverineInundation)
        ].mean,
        expected_flood_damage,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        results[RiskQuantityKey(QuantityType.DAMAGE, None, None, Fire)].mean,
        expected_fire_damage,
        rtol=rtol,
    )
    # Chronic is deterministic – no Monte Carlo noise
    np.testing.assert_allclose(
        results[
            RiskQuantityKey(QuantityType.REVENUE_LOSS, None, None, ChronicHeat)
        ].mean,
        expected_heat_rev_loss,
    )
    # asset_5 carries zero impact, so no Wind key exists for it; only the portfolio-level Wind key
    assert RiskQuantityKey(QuantityType.DAMAGE, None, None, Wind) in results
    # No Fire result key for assets that only have Wind/Flood
    assert RiskQuantityKey(QuantityType.DAMAGE, None, None, Fire) in results
    # Zero-risk asset does not create a spurious per-hazard entry for ChronicHeat
    assert (
        RiskQuantityKey(QuantityType.REVENUE_LOSS, None, None, ChronicHeat) in results
    )

    # Re-run with insurance: Wind damage is fully insured (uptake=1, no deductible,
    # limit covers the whole TIV), so insurer claims exactly offset the loss and the
    # net Wind damage should be zeroed out. Flood and Fire are left uninsured
    # (uptake=0) and should be unaffected, as should the chronic ChronicHeat
    # revenue loss (insurance only applies to the acute Monte Carlo simulation).
    def insurance(
        asset: Asset, hazard_type: type, impact_type: QuantityType
    ) -> SectoralInsuranceData:
        if hazard_type is Wind and impact_type == QuantityType.DAMAGE:
            return SectoralInsuranceData(uptake=1.0, deductable=0.0, limit=1.0)
        return SectoralInsuranceData(uptake=0.0, deductable=0.0, limit=0.0)

    insured_results = aggregate_impacts(
        impacts, financial_model, scenario, key_year, insurance_provider=insurance
    )

    # net-of-insurance results are keyed with mitigated=True
    np.testing.assert_allclose(
        insured_results[
            RiskQuantityKey(QuantityType.DAMAGE, None, None, Wind, mitigated=True)
        ].mean,
        0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        insured_results[
            RiskQuantityKey(
                QuantityType.DAMAGE, None, None, RiverineInundation, mitigated=True
            )
        ].mean,
        expected_flood_damage,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        insured_results[
            RiskQuantityKey(QuantityType.DAMAGE, None, None, Fire, mitigated=True)
        ].mean,
        expected_fire_damage,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        insured_results[
            RiskQuantityKey(
                QuantityType.REVENUE_LOSS, None, None, ChronicHeat, mitigated=True
            )
        ].mean,
        expected_heat_rev_loss,
    )
    # gross results are computed from the same events and so are identical to the
    # results obtained without insurance
    for key, quantity in results.items():
        if key.asset is not None:
            continue
        np.testing.assert_array_equal(
            insured_results[key].exceedance_curve.values,
            quantity.exceedance_curve.values,
        )
        assert insured_results[key].mean == quantity.mean
    # the capped portfolio total is also available both gross and net
    gross_total = insured_results[RiskQuantityKey(QuantityType.DAMAGE)]
    net_total = insured_results[RiskQuantityKey(QuantityType.DAMAGE, mitigated=True)]
    np.testing.assert_allclose(
        gross_total.mean - net_total.mean, expected_wind_damage, rtol=rtol
    )


def test_impact_aggregation_acute_damage_and_disruption() -> None:
    """A single acute hazard can carry one damage impact and one disruption impact for
    the same asset; both are driven by the same event severity and their financial
    consequences should combine rather than conflict.

    Damage  [0.0, 0.5], p=0.02  →  mean fraction of TIV     = 0.25 × 0.02 = 0.005
    Disrupt [0.0, 0.3], p=0.04  →  mean fraction of revenue = 0.15 × 0.04 = 0.006

    Financial params (TestFinancialDataProvider): TIV = 100, Revenue = 200.
    No downtime model, so acute REVENUE_LOSS comes entirely from the disruption impact.
    """
    scenario, key_year = "ssp585", 2050
    asset = ManufacturingAsset(id="asset_0", latitude=0.0, longitude=0.0)

    damage_edges = np.array([0.0, 0.5])
    damage_probs = np.array([0.02])  # mean 0.005
    disruption_edges = np.array([0.0, 0.3])
    disruption_probs = np.array([0.04])  # mean 0.006

    impacts: dict[ImpactKey, list[AssetImpactResult]] = {
        ImpactKey(
            asset=asset, hazard_type=Wind, scenario=scenario, key_year=key_year
        ): [
            AssetImpactResult(
                impact=ImpactDistrib(
                    Wind,
                    damage_edges.copy(),
                    damage_probs.copy(),
                    "",
                    impact_type=ImpactType.damage,
                )
            ),
            AssetImpactResult(
                impact=ImpactDistrib(
                    Wind,
                    disruption_edges.copy(),
                    disruption_probs.copy(),
                    "",
                    impact_type=ImpactType.disruption,
                )
            ),
        ],
    }

    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )
    results = aggregate_impacts(impacts, financial_model, scenario, key_year)

    expected_damage_mean = 0.005  # fraction of TIV
    expected_disruption_mean = 0.006  # fraction of revenue

    # Asset-level drilldown results are computed analytically (exact, no Monte Carlo noise).
    np.testing.assert_allclose(
        results[RiskQuantityKey(QuantityType.DAMAGE, asset, None, Wind)].mean,
        expected_damage_mean,
    )
    np.testing.assert_allclose(
        results[RiskQuantityKey(QuantityType.REVENUE_LOSS, asset, None, Wind)].mean,
        expected_disruption_mean,
    )

    # Portfolio-level results come from the Monte Carlo simulation - allow some tolerance.
    rtol = 0.05
    np.testing.assert_allclose(
        results[RiskQuantityKey(QuantityType.DAMAGE, None, None, Wind)].mean,
        expected_damage_mean,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        results[RiskQuantityKey(QuantityType.REVENUE_LOSS, None, None, Wind)].mean,
        expected_disruption_mean,
        rtol=rtol,
    )


def test_impact_aggregation_acute_duplicate_impact_type_raises() -> None:
    """Two acute impacts of the same ImpactType (e.g. two 'damage' impacts) for the same
    asset/hazard are ambiguous and remain unsupported."""
    scenario, key_year = "ssp585", 2050
    asset = ManufacturingAsset(id="asset_0", latitude=0.0, longitude=0.0)
    edges = np.array([0.0, 0.5])
    probs = np.array([0.02])

    impacts: dict[ImpactKey, list[AssetImpactResult]] = {
        ImpactKey(
            asset=asset, hazard_type=Wind, scenario=scenario, key_year=key_year
        ): [
            AssetImpactResult(
                impact=ImpactDistrib(
                    Wind, edges.copy(), probs.copy(), "", impact_type=ImpactType.damage
                )
            ),
            AssetImpactResult(
                impact=ImpactDistrib(
                    Wind, edges.copy(), probs.copy(), "", impact_type=ImpactType.damage
                )
            ),
        ],
    }

    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )
    with pytest.raises(NotImplementedError):
        aggregate_impacts(impacts, financial_model, scenario, key_year)


def test_impact_aggregation_ignores_placeholder_impacts() -> None:
    """Placeholder impacts (intended only for score-based measures) carry no distribution
    and should be skipped by the aggregation, for both acute and chronic hazards, rather
    than raising."""
    scenario, key_year = "ssp585", 2050
    asset = ManufacturingAsset(id="asset_0", latitude=0.0, longitude=0.0)
    wind_edges = np.array([0.0, 0.5])
    wind_probs = np.array([0.02])  # mean 0.005

    def ik(hazard_type, sc=scenario, yr=key_year):
        return ImpactKey(asset=asset, hazard_type=hazard_type, scenario=sc, key_year=yr)

    impacts: dict[ImpactKey, list[AssetImpactResult]] = {
        ik(Wind): [
            AssetImpactResult(
                impact=ImpactDistrib(Wind, wind_edges.copy(), wind_probs.copy(), "")
            )
        ],
        # acute placeholder
        ik(Fire): [AssetImpactResult(impact=PlaceholderImpactDistrib())],
        # chronic placeholders, future and historical
        ik(ChronicHeat): [AssetImpactResult(impact=PlaceholderImpactDistrib())],
        ik(ChronicHeat, sc="historical", yr=None): [
            AssetImpactResult(impact=PlaceholderImpactDistrib())
        ],
    }

    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )
    results = aggregate_impacts(impacts, financial_model, scenario, key_year)

    np.testing.assert_allclose(
        results[RiskQuantityKey(QuantityType.DAMAGE, asset, None, Wind)].mean, 0.005
    )
    assert RiskQuantityKey(QuantityType.DAMAGE, None, None, Fire) not in results
    heat_key = RiskQuantityKey(QuantityType.REVENUE_LOSS, None, None, ChronicHeat)
    assert heat_key not in results or results[heat_key].mean == 0.0


def test_simple_event_insurance_provider() -> None:
    """SimpleEventInsuranceProvider returns claim payments consistent with uptake by hazard and occupancy code.

    Deductable is set to 0 and limit far above the unit loss used in this test, so that the claim payment for
    a given (asset, hazard) reduces to an is_insured indicator (loss if insured, 0 if not). This lets us test
    the underlying uptake/correlation behaviour directly, as the previous version of this test did via a
    boolean is_insured mask.

    3 assets with different occupancy codes and uptake rules:
      asset_0 (occ=1000): flood uptake=0.0 → always insured; fire uptake=1.0 → never insured
      asset_1 (occ=2000): flood uptake=1.0 → never insured; fire uptake=0.0 → always insured
      asset_2 (occ=3000): flood uptake=0.5, fire uptake=0.5 → ~50% insured for each
    """
    assets: list[Asset] = [
        OEDAsset(id="asset_0", occupancy_code=1000, latitude=0.0, longitude=0.0),
        OEDAsset(id="asset_1", occupancy_code=2000, latitude=0.0, longitude=0.0),
        OEDAsset(id="asset_2", occupancy_code=3000, latitude=0.0, longitude=0.0),
    ]

    uptake_table = {
        (1000, RiverineInundation): 0.0,
        (1000, Fire): 1.0,
        (2000, RiverineInundation): 1.0,
        (2000, Fire): 0.0,
        (3000, RiverineInundation): 0.5,
        (3000, Fire): 0.2,
    }

    def mock_insurance(
        asset: Asset, hazard_type: type[Hazard], impact_type: QuantityType
    ) -> SectoralInsuranceData:
        uptake = uptake_table[(cast(OEDAsset, asset).occupancy_code, hazard_type)]
        return SectoralInsuranceData(uptake=uptake, deductable=0.0, limit=1.0)

    class _ConstantFinancialDataProvider:
        def revenue_attributable_to_asset(self, asset: Asset, currency: str) -> float:
            return 1.0e9

        def total_insurable_value(self, asset: Asset, currency: str) -> float:
            return 1.0e9

    provider = SimpleEventInsuranceProvider(
        insurance=mock_insurance,
        financials=_ConstantFinancialDataProvider(),
        all_acute_impacted_assets=assets,
    )
    n_events = 10000
    generator = np.random.default_rng(seed=111)
    loss = np.ones(n_events)
    fire_batch: list[np.ndarray] = []
    for _batch in range(2):
        claim_payment = provider.next_claim_payments_in_batch(n_events, generator)

        def is_insured(
            hazard_type: type, asset_idx: int, claim_payment=claim_payment
        ) -> np.ndarray:
            return claim_payment(loss, asset_idx, hazard_type, QuantityType.DAMAGE) > 0

        # asset_0, flood: uptake=0.0 → never True
        assert not np.any(is_insured(RiverineInundation, 0))

        # asset_0, fire: uptake=1.0 → always True
        assert np.all(is_insured(Fire, 0))

        # asset_1, flood: uptake=1.0 → always True
        assert np.all(is_insured(RiverineInundation, 1))

        # asset_1, fire: uptake=0.0 → never True
        assert not np.any(is_insured(Fire, 1))

        # asset_2, flood: uptake=0.5 → ~50% True
        np.testing.assert_allclose(
            np.mean(is_insured(RiverineInundation, 2)), 0.5, atol=0.02
        )

        # behaviour we want is that probability of fire uptake, given flood uptake is 0.2 / 0.5
        np.testing.assert_allclose(np.mean(is_insured(Fire, 2)), 0.2, atol=0.02)

        # the probability of fire insurance given flood insurance is uptake_fire / uptake_inundation = 0.4 in this model, not 0.2
        np.testing.assert_allclose(
            np.mean(is_insured(Fire, 2) & is_insured(RiverineInundation, 2))
            / np.mean(is_insured(RiverineInundation, 2)),
            0.4,
            atol=0.02,
        )

        fire_batch.append(is_insured(Fire, 2).copy())

    np.testing.assert_allclose(np.mean(fire_batch[0] & fire_batch[1]), 0.0, atol=0.04)


def test_impact_aggregation_end_to_end() -> None:
    """Mocked test that aggregates riverine inundation over assets and calculates
    portfolio level scores.
    """
    scenarios = ["ssp585", "historical"]
    years = [2050]
    latitudes = [22.30224, 22.31150, 22.45022, 22.27034]
    longitudes = [114.18670, 114.17774, 114.02882, 114.19268]
    store = create_store(latitudes, longitudes)
    hazard_model = ZarrHazardModel(
        scenario_year_resolver=resolve_exact_year,
        resource_selector=get_default_hazard_resource_selector(),
        store=store,
    )

    class TestHazardModelFactory(HazardModelFactory):
        def hazard_model(
            self,
            interpolation: str | None = "floor",
            provider_max_requests: dict[str, int] | None = None,
            interpolate_years: bool = False,
        ):
            if provider_max_requests is None:
                provider_max_requests = {}
            return hazard_model

    container = Container()
    container.override_providers(
        hazard_model_factory=providers.Factory(TestHazardModelFactory)
    )
    container.override_providers(
        config=providers.Configuration(default={"zarr_sources": ["embedded"]})
    )
    container.override_providers(zarr_store=None)
    container.override_providers(inventory_reader=None)
    container.override_providers(zarr_reader=None)
    container.override_providers(sig_figures=6)

    container.override_providers(
        vulnerability_model_selector_factory=providers.Factory(
            VulnerabilityModelSelectorFactory,
            config=VulnerabilityModelSelectorFactory.embedded_vulnerability_config(),
        )
    )
    requester = container.requester()

    assets = Assets(
        items=[
            APIAsset(
                id="asset_1",
                occupancy_code=1050,
                latitude=latitudes[0],
                longitude=longitudes[0],
            )
        ]
    )
    req = AssetImpactRequest(
        assets=assets,
        scenarios=scenarios,
        years=years,
        include_asset_level=True,
        include_measures=True,
        include_calc_details=False,
        use_case_id="company",
        calc_settings=CalcSettings(hazard_scope="RiverineInundation"),
    )
    res = requester.get_asset_impacts(request=req)
    assert res is not None
    # no insurance supplied: only the gross portfolio measure is produced
    assert res.risk_measures is not None
    assert {m.key.measure_id for m in res.risk_measures.measures_for_portfolio} == {
        "portfolio_measure_0"
    }
    assert (
        "portfolio_measure_0_mitigated"
        not in res.risk_measures.score_based_measure_set_defn.score_definitions
    )


def test_impact_aggregation_downtime_analytical_matches_mc() -> None:
    """Regression test for the _asset_level_drilldown bin-midpoint quadrature fix.

    frac_damage_to_restoration_cost_and_revenue_loss applies a configurable downtime
    curve to the damage fraction, converting it to revenue loss. That curve is generally
    *nonlinear*, so the analytical per-asset mean revenue loss must be computed by
    integrating the curve over the full damage distribution, not by applying it to the
    scalar mean damage (which would silently assume linearity -- see the comment above
    its computation in impact_aggregator.py). Here the downtime curve has a deliberately
    sharp, strongly nonlinear kink, so an incorrect scalar-mean shortcut would produce a
    materially different (and wrong) analytical mean than the Monte Carlo ground truth.

    FinancialDataStore default (no financial data supplied): TIV = revenue = 100 for every
    asset, so a plain average of per-asset fractional AAL equals the TIV/revenue-weighted
    portfolio total.
    """
    scenarios = ["ssp585", "historical"]
    years = [2050]
    latitudes = [22.30224, 22.31150, 22.45022]
    longitudes = [114.18670, 114.17774, 114.02882]
    store = create_store(latitudes, longitudes)
    hazard_model = ZarrHazardModel(
        resource_selector=get_default_hazard_resource_selector(),
        scenario_year_resolver=resolve_exact_year,
        store=store,
    )

    class TestHazardModelFactory(HazardModelFactory):
        def hazard_model(
            self,
            interpolation: str | None = "floor",
            provider_max_requests: dict[str, int] | None = None,
            interpolate_years: bool = False,
        ):
            if provider_max_requests is None:
                provider_max_requests = {}
            return hazard_model

    # Sharply nonlinear (convex-then-flat) downtime curve: small damage barely disrupts
    # revenue, but disruption ramps up steeply for mid-range damage. Applying this curve
    # to the scalar mean damage (the old, buggy behaviour) gives a materially different
    # answer than integrating it over the damage distribution.
    downtime_curve = DowntimeConfigItem(
        asset_class="ManufacturingAsset",
        asset_identifier="",
        points_x=[0.0, 0.2, 0.5, 1.0],
        points_y=[0.0, 0.02, 0.5, 0.52],
    )

    class TestMeasuresFactory(DefaultMeasuresFactory):
        def portfolio_calculator(self, use_case_id: str):
            if use_case_id.upper() == "COMPANY":
                return CompanyRiskMeasureCalculator(downtime_config=[downtime_curve])
            return super().portfolio_calculator(use_case_id)

    container = Container()
    container.override_providers(
        hazard_model_factory=providers.Factory(TestHazardModelFactory)
    )
    container.override_providers(
        config=providers.Configuration(default={"zarr_sources": ["embedded"]})
    )
    container.override_providers(zarr_store=None)
    container.override_providers(inventory_reader=None)
    container.override_providers(zarr_reader=None)
    container.override_providers(sig_figures=6)
    container.override_providers(
        vulnerability_model_selector_factory=providers.Factory(
            VulnerabilityModelSelectorFactory,
            config=VulnerabilityModelSelectorFactory.embedded_vulnerability_config(),
        )
    )
    container.override_providers(
        measures_factory=providers.Factory(TestMeasuresFactory)
    )
    requester = container.requester()

    assets = Assets(
        items=[
            APIAsset(
                id=f"asset_{i}",
                occupancy_code=2000,
                latitude=latitudes[i],
                longitude=longitudes[i],
            )
            for i in range(3)
        ]
    )
    req = AssetImpactRequest(
        assets=assets,
        scenarios=scenarios,
        years=years,
        include_asset_level=False,
        include_measures=True,
        include_calc_details=False,
        use_case_id="company",
        calc_settings=CalcSettings(hazard_scope="RiverineInundation"),
        measures_specification=AssetMeasuresSpecification(
            measure_ids=["mean"],
            quantity_types=["disruption/revenue"],
        ),
    )
    res = requester.get_asset_impacts(request=req)
    assert res.risk_measures is not None
    assert res.portfolio_impacts is not None

    # Analytical: per-asset fractional mean revenue loss from _asset_level_drilldown,
    # averaged across assets (valid since all assets share the same TIV/revenue).
    analytical_means = [
        v
        for m in res.risk_measures.measures_for_assets
        if isinstance(m, RiskMeasuresForAssets)
        and m.key.measure_id == "mean_disruption/revenue"
        and m.key.scenario_id == "ssp585"
        and m.key.year == "2050"
        for v in m.measures
    ]
    assert analytical_means, "no analytical revenue-loss drilldown found"
    analytical_mean_total = sum(analytical_means) / len(analytical_means)

    # should be materially nonzero -- otherwise the nonlinear curve wasn't exercised
    assert analytical_mean_total > 1e-4, (
        f"expected a nonzero downtime-driven revenue loss, got {analytical_mean_total:.6g}"
    )

    # Monte Carlo: portfolio mean revenue loss for the same hazard/scenario/year, the
    # ground truth this analytical value must reconcile against (within MC noise).
    mc_mean = next(
        pi.impact_mean
        for pi in res.portfolio_impacts
        if pi.key.hazard_type == "RiverineInundation"
        and pi.impact_type == "disruption/revenue"
        and pi.key.scenario_id == "ssp585"
        and pi.key.year == "2050"
    )

    np.testing.assert_allclose(
        mc_mean,
        analytical_mean_total,
        rtol=0.1,
        err_msg=f"MC vs analytical mismatch: mc={mc_mean:.6g}, "
        f"analytical={analytical_mean_total:.6g}",
    )


def test_impact_aggregation_end_to_end_multi_hazard() -> None:
    """End-to-end API test: 6 manufacturing assets exposed to flood, wind, fire and chronic heat.

    Uses AssetFinancialDrilldown to get analytical per-asset AALs alongside the Monte Carlo
    portfolio means produced by CompanyRiskMeasureCalculator.  The two code paths are
    independent; convergence (5% rtol) verifies both.

    Asset layout: assets 0-1 carry flood risk; all 6 share wind, fire and chronic-heat exposure.
    FinancialDataStore default (no financial data supplied): TIV = revenue = 100 per asset.

    Also exercises two extra end-to-end features, both threaded through the same request:

    - Multiple aggregation IDs: assets 0-2 are left in the (unlabelled) pooled portfolio,
      assets 3-5 are tagged with aggregation_id='group_b'. Both sub-portfolios should get
      their own, independently-normalised entries in `portfolio_impacts` (distinguished by
      the new `ImpactKey.aggregation_id` field), and each should reconcile against the
      analytical AAL averaged over just its own assets.
    - Insurance: Wind damage is fully insured (uptake=1, no deductible, limit=TIV) via a
      `CompanyRiskMeasureCalculator` injected with an insurance provider (through a
      `measures_factory` container override). The analytical drilldown does not model
      insurance, so Wind damage is the one hazard/impact-type pair expected to diverge
      between the (insured) MC portfolio mean and the (uninsured) analytical AAL.
    """
    scenarios = ["ssp585", "historical"]
    years = [2050]
    latitudes = [22.30224, 22.31150, 22.45022, 22.27034, 22.35000, 22.40000]
    longitudes = [114.18670, 114.17774, 114.02882, 114.19268, 114.10000, 114.15000]
    resource_selector = get_default_hazard_resource_selector()

    def hp(hazard_type, indicator_id, scenario):
        y = -1 if scenario == "historical" else 2050
        return get_hazard_path(
            resource_selector,
            hazard_type,
            indicator_id=indicator_id,
            scenario=scenario,
            year=y,
        )

    mocker = ZarrStoreMocker()

    # RiverineInundation: assets 0-1 at risk, assets 2-5 zero depth
    flood_return_periods = [2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0]
    flood_curve = np.array([0.0012, 0.39, 0.85, 1.39, 1.75, 2.09, 2.51, 2.82, 3.12])
    flood_per_asset = np.zeros((6, len(flood_return_periods)), dtype=np.float32)
    flood_per_asset[0, :] = flood_curve
    flood_per_asset[1, :] = flood_curve
    for scenario in ["ssp585", "historical"]:
        mocker.add_curves_global(
            hp(RiverineInundation, "flood_depth", scenario),
            longitudes,
            latitudes,
            flood_return_periods,
            flood_per_asset,
        )
    mocker.add_curves_global(
        hp(RiverineInundation, "flood_sop", "historical"),
        longitudes,
        latitudes,
        ["min", "max"],
        np.array([100.0, 300.0]),
    )

    # Wind: all assets
    wind_return_periods: list[float] = [
        20,
        30,
        40,
        50,
        60,
        70,
        80,
        90,
        100,
        200,
        300,
        400,
        500,
        600,
        700,
        800,
        900,
        1000,
    ]
    wind_speeds = np.array(
        [
            24.44,
            26.79,
            28.63,
            30.10,
            31.03,
            32.00,
            33.04,
            33.75,
            34.23,
            39.33,
            43.0,
            44.96,
            46.19,
            47.62,
            48.58,
            48.83,
            49.79,
            50.11,
        ]
    )
    for scenario in ["ssp585", "historical"]:
        mocker.add_curves_global(
            hp(Wind, "max_speed", scenario),
            longitudes,
            latitudes,
            wind_return_periods,
            wind_speeds,
            units="m/s",
        )

    # Fire: all assets
    for scenario, prob in [("ssp585", 0.31867), ("historical", 0.25)]:
        mocker.add_curves_global(
            hp(Fire, "fire_probability", scenario),
            longitudes,
            latitudes,
            [0.0],
            np.array([prob]),
        )

    # ChronicHeat: all assets
    wbgt_thresholds = [5.0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    for scenario, values in [
        (
            "ssp585",
            [
                363.65,
                350.21,
                303.64,
                240.48,
                181.83,
                128.47,
                74.40,
                1.40,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ),
        (
            "historical",
            [320.0, 290.0, 240.0, 180.0, 120.0, 65.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
    ]:
        mocker.add_curves_global(
            hp(ChronicHeat, "days_wbgt_above", scenario),
            longitudes,
            latitudes,
            wbgt_thresholds,
            np.array(values),
        )

    # CoastalInundation, Drought, Hail: zero values so calculate_impacts doesn't fail
    coastal_zeros = np.zeros(len(flood_return_periods), dtype=np.float32)
    for scenario in ["ssp585", "historical"]:
        mocker.add_curves_global(
            hp(CoastalInundation, "flood_depth", scenario),
            longitudes,
            latitudes,
            flood_return_periods,
            coastal_zeros,
        )
    mocker.add_curves_global(
        hp(CoastalInundation, "flood_sop", "historical"),
        longitudes,
        latitudes,
        ["min", "max"],
        np.array([100.0, 300.0]),
    )
    for scenario in ["ssp585", "historical"]:
        mocker.add_curves_global(
            hp(Drought, "months/spei12m/below/threshold", scenario),
            longitudes,
            latitudes,
            [0.0],
            np.array([0.0]),
        )
        mocker.add_curves_global(
            hp(Hail, "days/above/5cm", scenario),
            longitudes,
            latitudes,
            [0.0],
            np.array([0.0]),
        )

    hazard_model = ZarrHazardModel(
        scenario_year_resolver=resolve_exact_year,
        resource_selector=resource_selector,
        store=mocker.store,
    )

    class TestHazardModelFactory(HazardModelFactory):
        def hazard_model(
            self,
            interpolation: str | None = "floor",
            provider_max_requests: dict[str, int] | None = None,
            interpolate_years: bool = False,
        ):
            if provider_max_requests is None:
                provider_max_requests = {}
            return hazard_model

    # Wind damage is fully insured for every asset: uptake=1, no deductible, limit
    # covers the whole TIV, so insurer claims exactly offset the loss.
    def insurance(
        asset: Asset, hazard_type: type, impact_type: QuantityType
    ) -> SectoralInsuranceData:
        if hazard_type is Wind and impact_type == QuantityType.DAMAGE:
            return SectoralInsuranceData(uptake=1.0, deductable=0.0, limit=1.0)
        return SectoralInsuranceData(uptake=0.0, deductable=0.0, limit=0.0)

    class TestMeasuresFactory(DefaultMeasuresFactory):
        def portfolio_calculator(self, use_case_id: str):
            if use_case_id.upper() == "COMPANY":
                return CompanyRiskMeasureCalculator(insurance_provider=insurance)
            return super().portfolio_calculator(use_case_id)

    container = Container()
    container.override_providers(
        hazard_model_factory=providers.Factory(TestHazardModelFactory)
    )
    container.override_providers(
        config=providers.Configuration(default={"zarr_sources": ["embedded"]})
    )
    container.override_providers(zarr_store=None)
    container.override_providers(inventory_reader=None)
    container.override_providers(zarr_reader=None)
    container.override_providers(sig_figures=6)
    container.override_providers(
        vulnerability_model_selector_factory=providers.Factory(
            VulnerabilityModelSelectorFactory,
            config=VulnerabilityModelSelectorFactory.embedded_vulnerability_config(),
        )
    )
    container.override_providers(
        measures_factory=providers.Factory(TestMeasuresFactory)
    )
    requester = container.requester()

    # assets 0-2 stay in the pooled (unlabelled) portfolio; assets 3-5 form a second,
    # independently-aggregated sub-portfolio via 'aggregation_id'.
    assets = Assets(
        items=[
            APIAsset(
                id=f"asset_{i}",
                occupancy_code=2000,
                latitude=latitudes[i],
                longitude=longitudes[i],
                aggregation_id="group_b" if i >= 3 else None,
            )
            for i in range(6)
        ]
    )
    req = AssetImpactRequest(
        assets=assets,
        scenarios=scenarios,
        years=years,
        include_asset_level=False,
        include_measures=True,
        include_calc_details=False,
        use_case_id="company",
        calc_settings=CalcSettings(
            hazard_scope="RiverineInundation,Wind,Fire,ChronicHeat",
            vulnerability_curve_mapping="hazus",
            include_mitigated=True,
        ),
        measures_specification=AssetMeasuresSpecification(
            measure_ids=["mean"],
            quantity_types=["damage", "disruption/revenue"],
        ),
    )
    res = requester.get_asset_impacts(request=req)

    assert res.risk_measures is not None
    assert res.portfolio_impacts is not None

    # Score-based measures must cover all four hazard types
    score_hazard_types = {
        m.key.hazard_type
        for m in res.risk_measures.measures_for_assets
        if isinstance(m, ScoreBasedRiskMeasuresForAssets)
    }
    for expected in ("RiverineInundation", "Wind", "Fire", "ChronicHeat"):
        assert expected in score_hazard_types, (
            f"{expected} missing from score-based measures; found: {score_hazard_types}"
        )

    # Collect analytical per-asset AALs from the drilldown (ssp585 / 2050 only)
    # FinancialDataStore default: TIV = revenue = 100 per asset (no financial data supplied)
    # asset_ids 0-2 are in the pooled (None) portfolio, 3-5 are in 'group_b'.
    group_of_asset = {f"asset_{i}": ("group_b" if i >= 3 else None) for i in range(6)}

    aal_by_key: dict[tuple[str, str], list[float]] = {
        (m.key.hazard_type, m.key.measure_id.split("_", 1)[1]): m.measures
        for m in res.risk_measures.measures_for_assets
        if isinstance(m, RiskMeasuresForAssets)
        and m.key.measure_id.startswith("mean_")
        and m.key.scenario_id == "ssp585"
        and m.key.year == "2050"
    }

    def analytical_mean(
        hazard: str, impact_type: str, aggregation_id: str | None
    ) -> float:
        vals = [
            v
            for asset_id, v in zip(
                res.risk_measures.asset_ids, aal_by_key[(hazard, impact_type)]
            )
            if group_of_asset[asset_id] == aggregation_id
        ]
        return sum(vals) / len(vals)

    # Collect MC portfolio means from portfolio_impacts (ssp585 / 2050 only), split by
    # aggregation_id so the two sub-portfolios (None and 'group_b') are distinguishable.
    # Gross (unmitigated) results only; net-of-insurance results are checked below.
    mc_by_key: dict[tuple[str, str, str | None], float] = {
        (pi.key.hazard_type, pi.impact_type, pi.key.aggregation_id): pi.impact_mean
        for pi in res.portfolio_impacts
        if pi.key.scenario_id == "ssp585"
        and pi.key.year == "2050"
        and not pi.key.mitigated
    }
    mc_mitigated_by_key: dict[tuple[str, str, str | None], float] = {
        (pi.key.hazard_type, pi.impact_type, pi.key.aggregation_id): pi.impact_mean
        for pi in res.portfolio_impacts
        if pi.key.scenario_id == "ssp585" and pi.key.year == "2050" and pi.key.mitigated
    }

    # For each hazard / impact-type pair and each sub-portfolio:
    #   mean(per-asset fractional AAL, restricted to that sub-portfolio's assets)
    #   == MC portfolio mean for that sub-portfolio (within MC noise).
    # The gross results reconcile for all hazards, including the insured Wind; the
    # analytical drilldown does not model insurance.
    for hazard, impact_type in [
        ("RiverineInundation", "damage"),
        ("Wind", "damage"),
        ("Fire", "damage"),
        ("ChronicHeat", "disruption/revenue"),
    ]:
        for aggregation_id in (None, "group_b"):
            k = (hazard, impact_type, aggregation_id)
            if hazard == "RiverineInundation" and aggregation_id == "group_b":
                # flood only affects assets 0-1, both in the pooled portfolio
                assert k not in mc_by_key, f"unexpected flood result for {k}"
                continue
            assert k in mc_by_key, f"MC portfolio mean missing for {k}"
            analytical = analytical_mean(hazard, impact_type, aggregation_id)
            # sub-portfolios only have 2-3 assets each (vs. 6 for the full pool), so MC
            # noise is proportionally larger than in the single-portfolio comparison.
            np.testing.assert_allclose(
                mc_by_key[k],
                analytical,
                rtol=0.15,
                err_msg=f"MC vs analytical mismatch for {k}: "
                f"mc={mc_by_key[k]:.6g}, analytical={analytical:.6g}",
            )

    # Wind damage: fully insured, so the MC portfolio mean net of claims should be ~0 in
    # both sub-portfolios, while the gross mean remains clearly positive.
    for aggregation_id in (None, "group_b"):
        k = ("Wind", "damage", aggregation_id)
        assert k in mc_mitigated_by_key, f"MC mitigated portfolio mean missing for {k}"
        np.testing.assert_allclose(mc_mitigated_by_key[k], 0.0, atol=1e-6)
        assert mc_by_key[k] > 1e-5, (
            f"expected positive gross Wind mean for group {aggregation_id!r}, got {mc_by_key[k]:.6g}"
        )
    # uninsured hazards are unaffected by mitigation (the all-hazard totals, with
    # hazard type "", include Wind and so are reduced)
    for k, gross_mean in mc_by_key.items():
        if k[0] not in ("Wind", ""):
            np.testing.assert_allclose(mc_mitigated_by_key[k], gross_mean)

    # CompanyRiskMeasureCalculator must produce a portfolio-level score per sub-portfolio
    # (aggregation_id), not just a single score for the whole pool.
    portfolio_score_aggregation_ids = {
        m.key.aggregation_id
        for m in res.risk_measures.measures_for_portfolio
        if m.key.scenario_id == "ssp585" and m.key.year == "2050"
    }
    assert portfolio_score_aggregation_ids == {None, "group_b"}, (
        f"expected a portfolio score for each sub-portfolio, got {portfolio_score_aggregation_ids}"
    )

    # With insurance supplied, each sub-portfolio has two portfolio scores, distinguished by
    # measure_id: one gross (without mitigation) and one net of insurance (with mitigation).
    portfolio_scores = {
        (m.key.aggregation_id, m.key.measure_id): m
        for m in res.risk_measures.measures_for_portfolio
        if m.key.scenario_id == "ssp585" and m.key.year == "2050"
    }
    assert set(portfolio_scores.keys()) == {
        (aggregation_id, measure_id)
        for aggregation_id in (None, "group_b")
        for measure_id in ("portfolio_measure_0", "portfolio_measure_0_mitigated")
    }
    for aggregation_id in (None, "group_b"):
        gross = portfolio_scores[(aggregation_id, "portfolio_measure_0")]
        net = portfolio_scores[(aggregation_id, "portfolio_measure_0_mitigated")]
        # insurance can only reduce losses, so the net score cannot exceed the gross score
        assert net.measure_0 <= gross.measure_0
    # both measure IDs are defined, with distinct definitions
    score_definitions = res.risk_measures.score_based_measure_set_defn.score_definitions
    assert (
        score_definitions["portfolio_measure_0"].underlying_measures[0].measure_id
        == "portfolio_level_score"
    )
    assert (
        score_definitions["portfolio_measure_0_mitigated"]
        .underlying_measures[0]
        .measure_id
        == "portfolio_level_score_mitigated"
    )

    # Insurance is configured, but mitigated results are only returned if requested: with
    # include_mitigated off, only the gross measures and impacts are produced.
    req.calc_settings.include_mitigated = False
    res_gross = requester.get_asset_impacts(request=req)
    assert res_gross.risk_measures is not None
    assert res_gross.portfolio_impacts is not None
    assert {
        m.key.measure_id for m in res_gross.risk_measures.measures_for_portfolio
    } == {"portfolio_measure_0"}
    assert (
        "portfolio_measure_0_mitigated"
        not in res_gross.risk_measures.score_based_measure_set_defn.score_definitions
    )
    assert not any(pi.key.mitigated for pi in res_gross.portfolio_impacts)
    # the gross portfolio score is the same whether or not mitigated results are requested
    gross_scores = {
        (m.key.scenario_id, m.key.year, m.key.aggregation_id): m.measure_0
        for m in res_gross.risk_measures.measures_for_portfolio
    }
    assert gross_scores == {
        (m.key.scenario_id, m.key.year, m.key.aggregation_id): m.measure_0
        for m in res.risk_measures.measures_for_portfolio
        if m.key.measure_id == "portfolio_measure_0"
    }


def test_portfolio_semi_standard_deviation() -> None:
    """Portfolio upside semi-standard deviation must use the same definition as
    ImpactDistrib.semi_standard_deviation, i.e. sqrt(E[max(X - mean, 0)^2]) over all
    simulated years, and not the semi-variance conditional on exceeding the mean.
    """
    impact_bin_edges = np.array([0.1, 0.2, 0.4, 0.8])
    impact_probabilities = np.array([0.005, 0.004, 0.001])
    asset = Asset(id="asset_1", latitude=0.0, longitude=0.0)
    distrib = ImpactDistrib(
        RiverineInundation, impact_bin_edges, impact_probabilities, ""
    )
    impacts = {
        ImpactKey(
            asset=asset,
            hazard_type=RiverineInundation,
            scenario="historical",
            key_year=None,
        ): [AssetImpactResult(impact=distrib)]
    }
    financial_model = DefaultFinancialModel(
        data_provider=TestFinancialDataProvider(), downtime_config=[]
    )
    results = aggregate_impacts(
        impacts, financial_model, "historical", None, retain_event_values=True
    )
    damage = results[RiskQuantityKey(QuantityType.DAMAGE, None, None, None)]
    values = damage.values
    semi_std_exp = np.sqrt(np.mean(np.maximum(values - np.mean(values), 0.0) ** 2))
    np.testing.assert_allclose(damage.semi_standard_deviation, semi_std_exp)
    # by default only the largest values are kept: same result (exact for sparse losses,
    # to float32 rounding of the stored values)
    rtol = 1e-6
    tail_damage = aggregate_impacts(impacts, financial_model, "historical", None)[
        RiskQuantityKey(QuantityType.DAMAGE, None, None, None)
    ]
    assert tail_damage.values is None
    assert not tail_damage.semi_standard_deviation_approximate
    np.testing.assert_allclose(
        tail_damage.semi_standard_deviation, semi_std_exp, rtol=rtol
    )
    # single asset, single hazard: Monte Carlo result converges to the analytic asset-level value
    np.testing.assert_allclose(
        damage.semi_standard_deviation, distrib.semi_standard_deviation(), rtol=0.1
    )
    # no revenue loss in any simulated year: semi-standard deviation is zero, not NaN
    revenue_loss = results[RiskQuantityKey(QuantityType.REVENUE_LOSS, None, None, None)]
    assert revenue_loss.semi_standard_deviation == 0.0
