from collections import defaultdict
from dataclasses import dataclass
import logging
from typing import Generator, NamedTuple, Optional
from typing_extensions import Protocol

import numpy as np

from physrisk.kernel.hazards import Hazard
from physrisk.kernel.impact_distrib import (
    EmptyImpactDistrib,
    ImpactDistrib,
    ImpactType,
    PlaceholderImpactDistrib,
)
from physrisk.kernel.insurance_model import InsuranceDataProvider
from physrisk.kernel.risk import Quantity, QuantityType, RiskQuantityKey
from physrisk.kernel.assets import Asset
from physrisk.kernel.curve import ExceedanceCurve
from physrisk.kernel.financial_model import FinancialDataProvider, FinancialModel
from physrisk.kernel.hazards import HazardKind
from physrisk.kernel.impact import AssetImpactResult, ImpactKey


logger = logging.getLogger(__name__)


class AggregationKeys(Protocol):
    def get_aggregation_keys(
        self, asset: Asset, hazard_type: Optional[type[Hazard]], quantity: QuantityType
    ) -> list[RiskQuantityKey]: ...

    """Returns a list of keys for aggregation.
    Returns:
        List[RiskQuantityKey]: List of keys for aggregation.
    """


class ContributionKey(NamedTuple):
    # key describing the contribution to the aggregated result
    asset_id: Optional[str] = None
    quantity: Optional[QuantityType] = None
    hazard_type: Optional[type[Hazard]] = None


class Aggregator:
    def __init__(
        self, key_provider: AggregationKeys, size: Optional[tuple[int, ...]] = None
    ):
        self.key_provider = key_provider
        self.aggregation_pools: dict[RiskQuantityKey, np.ndarray] = {}
        # also keep a record of the contributors:
        self.aggregation_pool_contribs: dict[RiskQuantityKey, set[ContributionKey]] = (
            defaultdict(set)
        )
        self.size = size

    def zero(self, shape: Optional[tuple[int, ...]] = None) -> None:
        if shape is not None:
            for k in self.aggregation_pools.keys():
                self.aggregation_pools[k] = np.zeros(shape)
        else:
            for k in self.aggregation_pools.keys():
                self.aggregation_pools[k] = np.zeros_like(self.aggregation_pools[k])

    def aggregate(
        self,
        asset: Asset,
        hazard_type: Optional[type[Hazard]],
        quantity: QuantityType,
        values: np.ndarray,
        slice: Optional[tuple[slice, ...]] = None,
    ):
        for key in self.key_provider.get_aggregation_keys(asset, hazard_type, quantity):
            if key not in self.aggregation_pools:
                size = self.size if self.size is not None else values.shape
                self.aggregation_pools[key] = np.zeros(size)
            if slice is not None:
                self.aggregation_pools[key][slice] += values  # type: ignore
            else:
                self.aggregation_pools[key] += values  # type: ignore
            self.aggregation_pool_contribs[key].add(
                ContributionKey(
                    asset_id=asset.id, quantity=quantity, hazard_type=hazard_type
                )
            )

    def reset(self):
        self.aggregation_pools = {}
        self.aggregation_pool_contribs = defaultdict(set)


class ByAssetAggregationKeys(AggregationKeys):
    """Aggregator that provides aggregated results by asset and quantity type."""

    def get_aggregation_keys(
        self, asset: Asset, hazard_type: Optional[type[Hazard]], quantity: QuantityType
    ) -> list[RiskQuantityKey]:
        return [
            RiskQuantityKey(asset=asset, quantity=quantity),
        ]


class PortfolioAggregationKeys(AggregationKeys):
    """Aggregator that provides a portfolio-wide total per quantity type, ignoring
    hazard type but split by portfolio via the asset's 'aggregation_id' attribute."""

    def get_aggregation_keys(
        self, asset: Asset, hazard_type: Optional[type[Hazard]], quantity: QuantityType
    ) -> list[RiskQuantityKey]:
        aggregation_id = asset.aggregation_id
        return [
            RiskQuantityKey(quantity=quantity, aggregation_id=aggregation_id),
        ]


class HazardQuantityAggregationKeys(AggregationKeys):
    """Aggregator that provides results by hazard type and quantity type, split by
    portfolio via the asset's 'aggregation_id' attribute."""

    def get_aggregation_keys(
        self, asset: Asset, hazard_type: Optional[type[Hazard]], quantity: QuantityType
    ) -> list[RiskQuantityKey]:
        aggregation_id = asset.aggregation_id
        return [
            RiskQuantityKey(
                quantity=quantity,
                hazard_type=hazard_type,
                aggregation_id=aggregation_id,
            ),
        ]


class AcuteImpactCurves(NamedTuple):
    """The (up to) two acute impacts for a given asset and hazard type: a damage
    impact (fraction of TIV) and/or a disruption impact (fraction of revenue),
    both driven by the same underlying event severity."""

    damage: Optional[tuple[ImpactDistrib, ExceedanceCurve]] = None
    disruption: Optional[tuple[ImpactDistrib, ExceedanceCurve]] = None


@dataclass
class _SimulationInputs:
    all_assets: set[Asset]
    all_assets_list: list[Asset]
    all_acute_impacted_assets: list[Asset]
    impacts_exceed_curves_sorted: dict[type[Hazard], list[AcuteImpactCurves]]
    idx_in_all_acute_impacted_assets: dict[
        type[Hazard], list[int]
    ]  # for each hazard the indices of the affected assets as look-up into all_acute_impacted_assets
    chronic_impacts_sorted: dict[type[Hazard], np.ndarray]
    chronic_hazards_in_scope: set[type[Hazard]]
    year: int  # resolved key_year, used for frac_disruption_to_revenue_loss


class _SimulationAggregators:
    """The set of aggregators used in the simulation for one variant of the losses
    (gross, or net of mitigation)."""

    def __init__(self, n_events: int):
        # aggregated impacts for batch of events for (asset, quantity) combinations
        self.by_asset_batch = Aggregator(key_provider=ByAssetAggregationKeys())
        # aggregated impacts for all events for (hazard, quantity) combinations
        self.by_hazard = Aggregator(
            key_provider=HazardQuantityAggregationKeys(), size=(n_events,)
        )
        # aggregated impacts for all events, summed over assets and hazards per (quantity, aggregation_id),
        # after capping per-asset totals at TIV / revenue
        self.portfolio = Aggregator(
            key_provider=PortfolioAggregationKeys(), size=(n_events,)
        )

    def results(self, mitigated: bool) -> dict[RiskQuantityKey, np.ndarray]:
        pools = {**self.by_hazard.aggregation_pools, **self.portfolio.aggregation_pools}
        return {k._replace(mitigated=mitigated): v for k, v in pools.items()}


def _has_distrib(impact: ImpactDistrib) -> bool:
    """False for impacts carrying no distribution: empty results, and placeholders
    (which are only intended for score-based risk measures)."""
    return not isinstance(impact, (EmptyImpactDistrib, PlaceholderImpactDistrib))


def _classify_impacts(
    impacts: dict[ImpactKey, list[AssetImpactResult]],
    scenario: str,
    key_year: Optional[int],
) -> tuple[
    set[Asset],
    dict[type[Hazard], set[Asset]],
    dict[ImpactKey, AcuteImpactCurves],
    set[type[Hazard]],
]:
    """Filter impacts by scenario/year; split into acute (with exceedance curves) and chronic.

    For acute hazards, at most one damage impact and one disruption impact (as determined by
    ImpactDistrib.impact_type) are permitted per asset/hazard type; they are driven by the same
    event severity, so both are kept and later sampled from the same quantile.
    """
    all_assets: set[Asset] = set()
    acute_impacted_assets: dict[type[Hazard], set[Asset]] = defaultdict(set)
    impacts_exceed_curves: dict[ImpactKey, AcuteImpactCurves] = {}
    chronic_hazards_in_scope: set[type[Hazard]] = set()

    for ik, airs in impacts.items():
        if ik.scenario != scenario or ik.key_year != key_year:
            continue
        all_assets.add(ik.asset)
        if ik.hazard_type.kind != HazardKind.ACUTE:
            chronic_hazards_in_scope.add(ik.hazard_type)
            continue
        non_empty_airs = [air for air in airs if _has_distrib(air.impact)]
        if not non_empty_airs:
            continue
        airs_by_type: dict[ImpactType, AssetImpactResult] = {}
        for air in non_empty_airs:
            impact_type = air.impact.impact_type
            if impact_type in airs_by_type:
                raise NotImplementedError(
                    f"Multiple {impact_type.name} impacts for asset {ik.asset} and hazard type "
                    f"{ik.hazard_type}: at most one damage and one disruption impact are "
                    "permitted per acute hazard."
                )
            airs_by_type[impact_type] = air

        curves: dict[ImpactType, tuple[ImpactDistrib, ExceedanceCurve]] = {}
        for impact_type, air in airs_by_type.items():
            exceed_curve = air.impact.to_exceedance_curve()
            if exceed_curve.get_value(1.0 / 1500.0) > 1e-6:
                curves[impact_type] = (air.impact, exceed_curve)

        if curves:
            impacts_exceed_curves[ik] = AcuteImpactCurves(
                damage=curves.get(ImpactType.damage),
                disruption=curves.get(ImpactType.disruption),
            )
            acute_impacted_assets[ik.hazard_type].add(ik.asset)

    return (
        all_assets,
        acute_impacted_assets,
        impacts_exceed_curves,
        chronic_hazards_in_scope,
    )


def _build_acute_structures(
    acute_impacted_assets: dict[type[Hazard], set[Asset]],
    impacts_exceed_curves: dict[ImpactKey, AcuteImpactCurves],
) -> tuple[
    list[Asset],
    dict[type[Hazard], list[AcuteImpactCurves]],
    dict[type[Hazard], list[int]],
]:
    """Build the sorted asset list, exceedance-curve lookups, and index maps for acute hazards."""
    all_acute_impacted_assets_set: set[Asset] = set()
    for hazard_type, assets in acute_impacted_assets.items():
        logger.info(f"Hazard type {hazard_type} has {len(assets)} non-zero impacts.")
        all_acute_impacted_assets_set.update(assets)

    all_acute_impacted_assets = sorted(
        all_acute_impacted_assets_set, key=lambda a: a.id if a.id is not None else ""
    )
    logger.info(
        f"There are {len(all_acute_impacted_assets)} assets with non-zero impacts for at least one hazard type."
    )

    idx_lookup = {val: i for i, val in enumerate(all_acute_impacted_assets)}
    impacts_exceed_curves_sorted: dict[type[Hazard], list[AcuteImpactCurves]] = (
        defaultdict(list)
    )
    idx_in_all_acute_impacted_assets: dict[type[Hazard], list[int]] = defaultdict(list)

    for hazard_type, assets in acute_impacted_assets.items():
        impacts_exceed_curves_for_hazard = {
            ik.asset: v
            for ik, v in impacts_exceed_curves.items()
            if ik.hazard_type == hazard_type
        }
        sorted_assets_for_hazard = sorted(
            assets, key=lambda a: a.id if a.id is not None else ""
        )
        indices = [idx_lookup[asset] for asset in sorted_assets_for_hazard]
        impacts_exceed_curves_sorted[hazard_type] = [
            impacts_exceed_curves_for_hazard[asset]
            for asset in sorted_assets_for_hazard
        ]
        idx_in_all_acute_impacted_assets[hazard_type] = indices

    return (
        all_acute_impacted_assets,
        impacts_exceed_curves_sorted,
        idx_in_all_acute_impacted_assets,
    )


def _build_chronic_arrays(
    chronic_hazards_in_scope: set[type[Hazard]],
    all_assets_list: list[Asset],
    impacts: dict[ImpactKey, list[AssetImpactResult]],
    scenario: str,
    key_year: Optional[int],
    financial_model: FinancialModel,
) -> dict[type[Hazard], np.ndarray]:
    """Pre-compute per-asset chronic impact deltas (future minus historical) for each chronic hazard."""
    chronic_impacts_sorted: dict[type[Hazard], np.ndarray] = {}
    for hazard_type in chronic_hazards_in_scope:
        year = key_year if key_year is not None else 0
        chronic_impacts_future = np.array(
            [
                sum(
                    float(
                        financial_model.frac_disruption_to_revenue_loss(
                            asset, np.array([i.impact.mean_impact()]), year, "EUR"
                        )[0]
                    )
                    for i in impacts.get(
                        ImpactKey(
                            asset=asset,
                            hazard_type=hazard_type,
                            scenario=scenario,
                            key_year=key_year,
                        ),
                        [],
                    )
                    if _has_distrib(i.impact)
                )
                for asset in all_assets_list
            ]
        )
        chronic_impacts_histo = np.array(
            [
                sum(
                    float(
                        financial_model.frac_disruption_to_revenue_loss(
                            asset, np.array([i.impact.mean_impact()]), year, "EUR"
                        )[0]
                    )
                    for i in impacts.get(
                        ImpactKey(
                            asset=asset,
                            hazard_type=hazard_type,
                            scenario="historical",
                            key_year=None,
                        ),
                        [],
                    )
                    if _has_distrib(i.impact)
                )
                for asset in all_assets_list
            ]
        )
        chronic_impacts_sorted[hazard_type] = (
            chronic_impacts_future - chronic_impacts_histo
        )
    return chronic_impacts_sorted


def _run_simulation(
    inputs: _SimulationInputs,
    financial_model: FinancialModel,
    asset_tiv: dict[Asset, float],
    asset_revenue: dict[Asset, float],
    n_events: int = 50000,
    event_batch_sz: int = 1000,
    insurance_provider: Optional[InsuranceDataProvider] = None,
) -> dict[RiskQuantityKey, np.ndarray]:
    """Run Monte Carlo simulation; return per-event impact arrays keyed by RiskQuantityKey.
    Gross (unmitigated) losses are always returned. If an insurance provider is supplied,
    losses net of insurance claim payments are also returned, keyed with mitigated=True;
    these are computed from the same sampled events as the gross losses."""
    severity_provider = UncorrelatedEventSeverityProvider(
        {h: len(v) for h, v in inputs.idx_in_all_acute_impacted_assets.items()}
    )
    generator = np.random.default_rng(seed=111)
    insurance_generator = np.random.default_rng(seed=222)

    gross_aggs = _SimulationAggregators(n_events)
    net_aggs = (
        _SimulationAggregators(n_events) if insurance_provider is not None else None
    )
    all_aggs = [gross_aggs] + ([net_aggs] if net_aggs is not None else [])

    logger.info(
        f"Starting to aggregate impacts for {n_events} events, in batches of {event_batch_sz}, "
        f"for {len(inputs.all_acute_impacted_assets)} assets."
    )

    event_insurance_provider = SimpleEventInsuranceProvider(
        insurance_provider,
        financial_model.financial_data_provider,
        inputs.all_acute_impacted_assets,
    )

    cap_assets: dict[tuple[_SimulationAggregators, QuantityType], list[Asset]] = {}
    asset_metadata: list[tuple[Optional[str], Optional[str]]] = []

    # for a batch of events
    for event_start in range(0, n_events, event_batch_sz):
        for aggs in all_aggs:
            aggs.by_asset_batch.zero()
        event_end = min(event_start + event_batch_sz, n_events)

        # insurance model: for each asset in the batch we draw variates
        # used to model if the asset is insured for a given hazard given statistical uptake
        claim_payment = event_insurance_provider.next_claim_payments_in_batch(
            event_end - event_start, insurance_generator
        )

        for (
            hazard_type,
            inv_severities,
        ) in severity_provider.next_inv_severities_in_batch(
            event_end - event_start, generator
        ):
            # get the severities for each zone for the batch of events of the given hazard type
            impacts_ec = inputs.impacts_exceed_curves_sorted[hazard_type]
            non_zero_indices = inputs.idx_in_all_acute_impacted_assets[hazard_type]
            sz_to_assets = severity_provider.severity_zone_to_asset_indices(hazard_type)
            for sz_idx in range(inv_severities.shape[0]):
                for asset_idx in sz_to_assets[sz_idx]:
                    curves = impacts_ec[asset_idx]
                    # same event -> same quantiles are applied to both the damage and
                    # disruption curves, so the two stay correlated to the one event.
                    quantiles = 1.0 - inv_severities[sz_idx, :]
                    idx_in_all_acute_impacted_assets = non_zero_indices[asset_idx]
                    asset = inputs.all_acute_impacted_assets[
                        idx_in_all_acute_impacted_assets
                    ]
                    damage = np.zeros_like(quantiles)
                    revenue_loss = np.zeros_like(quantiles)
                    if curves.damage is not None:
                        _, damage_curve = curves.damage
                        damage_samples = damage_curve.get_samples(quantiles)
                        damage, downtime_revenue_loss = (
                            financial_model.frac_damage_to_restoration_cost_and_revenue_loss(
                                asset, damage_samples, "EUR"
                            )
                        )
                        revenue_loss = revenue_loss + downtime_revenue_loss
                    if curves.disruption is not None:
                        _, disruption_curve = curves.disruption
                        disruption_samples = disruption_curve.get_samples(quantiles)
                        revenue_loss = revenue_loss + (
                            financial_model.frac_disruption_to_revenue_loss(
                                asset, disruption_samples, inputs.year, "EUR"
                            )
                        )
                    losses = [(gross_aggs, damage, revenue_loss)]
                    if net_aggs is not None:
                        # mitigation of losses through insurance claims (applied once to the
                        # combined pre-insurance value, i.e. one policy per quantity type):
                        net_damage = damage - claim_payment(
                            damage,
                            idx_in_all_acute_impacted_assets,
                            hazard_type,
                            QuantityType.DAMAGE,
                        )
                        net_revenue_loss = revenue_loss - claim_payment(
                            revenue_loss,
                            idx_in_all_acute_impacted_assets,
                            hazard_type,
                            QuantityType.REVENUE_LOSS,
                        )
                        losses.append((net_aggs, net_damage, net_revenue_loss))

                    for aggs, damage_val, revenue_loss_val in losses:
                        for val, qt in [
                            (damage_val, QuantityType.DAMAGE),
                            (revenue_loss_val, QuantityType.REVENUE_LOSS),
                        ]:
                            # aggregated impacts for all events for (hazard, quantity) combinations - not asset, important to reduce memory use
                            aggs.by_hazard.aggregate(
                                asset,
                                hazard_type,
                                qt,
                                val,
                                slice=(slice(event_start, event_end),),
                            )
                            # aggregated impacts for batch of events for (asset, quantity) combinations - more combinations, but only for the batch
                            aggs.by_asset_batch.aggregate(asset, hazard_type, qt, val)

        # Financial/insurance providers can change asset metadata during sampling.
        # A zero loss still creates portfolio keys and records contributors.
        # Fall back to the full cap loop if any asset's metadata has changed.
        if event_start == 0:
            asset_metadata = [
                (asset.id, asset.aggregation_id) for asset in inputs.all_assets_list
            ]
        elif cap_assets and any(
            asset.id != asset_id or asset.aggregation_id != aggregation_id
            for asset, (asset_id, aggregation_id) in zip(
                inputs.all_assets_list, asset_metadata
            )
        ):
            cap_assets.clear()

        for aggs in all_aggs:
            # chronic impacts applies to revenue loss (not mitigated by insurance):
            for hazard_type in inputs.chronic_hazards_in_scope:
                chronic_impacts = inputs.chronic_impacts_sorted[hazard_type]
                for idx, asset in enumerate(inputs.all_assets_list):
                    aggs.by_hazard.aggregate(
                        asset,
                        hazard_type,
                        QuantityType.REVENUE_LOSS,
                        chronic_impacts[idx],
                        slice=(slice(event_start, event_end),),
                    )
                    aggs.by_asset_batch.aggregate(
                        asset,
                        hazard_type,
                        QuantityType.REVENUE_LOSS,
                        chronic_impacts[idx],
                    )

            # cap per-asset totals (aggregated over hazards) at TIV / revenue
            for qt, cap in [
                (QuantityType.DAMAGE, asset_tiv),
                (QuantityType.REVENUE_LOSS, asset_revenue),
                (QuantityType.COSTS_INCREASE, asset_revenue),
            ]:
                # The first batch creates all portfolio keys, including zero losses.
                # With unchanged metadata, subsequent batches visit only assets
                # with a loss pool or a cap for which min(0, cap) is not zero.
                # Pool membership is invariant across batches because the same
                # acute/chronic inputs are visited.
                plan_key = (aggs, qt)
                assets = (
                    cap_assets[plan_key]
                    if plan_key in cap_assets
                    else inputs.all_assets
                )
                active_assets: list[Asset] = []
                for asset in assets:
                    key = RiskQuantityKey(quantity=qt, asset=asset)
                    cap_value = cap[asset]
                    if event_start == 0 and (
                        key in aggs.by_asset_batch.aggregation_pools
                        or not cap_value >= 0
                    ):
                        active_assets.append(asset)
                    capped = np.minimum(
                        aggs.by_asset_batch.aggregation_pools.get(key, np.array(0.0)),
                        cap_value,
                    )
                    aggs.portfolio.aggregate(
                        asset,
                        None,
                        qt,
                        capped,
                        slice=(slice(event_start, event_end),),
                    )
                if event_start == 0:
                    cap_assets[plan_key] = active_assets

        if (event_end // event_batch_sz) % 20 == 0:
            logger.info(f"Processed {event_end} events out of {n_events}.")

    # return combined by-hazard and capped 'total' results (one 'total' per portfolio, i.e. per aggregation_id)
    all_results = gross_aggs.results(mitigated=False)
    if net_aggs is not None:
        all_results.update(net_aggs.results(mitigated=True))
    return all_results


# Return-period probabilities used by _asset_level_drilldown (shared constant).
_DRILLDOWN_RETURN_PERIODS = np.array([10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0])
_DRILLDOWN_EXCEEDANCE_PROBS = 1.0 / _DRILLDOWN_RETURN_PERIODS  # descending


def _asset_level_drilldown(
    inputs: _SimulationInputs,
    financial_model: FinancialModel,
    asset_tiv: dict[Asset, float],
    asset_revenue: dict[Asset, float],
) -> dict[RiskQuantityKey, Quantity]:
    """Compute per-asset AAL and return-period losses analytically from the stored ImpactDistribs.

    Unlike _run_simulation (Monte Carlo), results are mostly exact — derived directly from
    the ImpactDistrib exceedance curves — so this is fast and noise-free. The one exception
    is the downtime-driven revenue-loss mean, which uses a bin-midpoint quadrature over the
    damage distribution (see comment at its computation below) and so is only exact when the
    downtime curve is linear within each bin.

    Returns one Quantity per (asset, hazard_type, quantity_type) entry with:
        mean                 — mean/AAL as a fraction of TIV (damage) or revenue (revenue loss)
        exceedance_curve     — fractional loss at each of _DRILLDOWN_RETURN_PERIODS
        semi_standard_deviation — upside semi-std as a fraction of TIV (damage only; 0 for revenue-loss / chronic)
        values               — None (no per-event array)

    Keys with asset=None are *not* produced here; use aggregate_impacts for portfolio totals.
    """
    results: dict[RiskQuantityKey, Quantity] = {}

    # --- Acute hazards -----------------------------------------------------------
    for hazard_type, impacts_ec in inputs.impacts_exceed_curves_sorted.items():
        non_zero_indices = inputs.idx_in_all_acute_impacted_assets[hazard_type]
        for asset_idx, curves in enumerate(impacts_ec):
            asset = inputs.all_acute_impacted_assets[non_zero_indices[asset_idx]]
            tiv = asset_tiv[asset]
            revenue = asset_revenue[asset]

            # revenue loss is the sum of any downtime-driven loss (from damage) and any
            # direct disruption loss, both at the same return periods / same event.
            rev_loss_at_rp = np.zeros(len(_DRILLDOWN_EXCEEDANCE_PROBS))
            mean_rev_loss = 0.0

            if curves.damage is not None:
                distrib, ec = curves.damage
                # Fractional impact at each return period; ensure non-decreasing after interp
                frac_at_rp = np.maximum.accumulate(
                    ec.get_value(_DRILLDOWN_EXCEEDANCE_PROBS)
                )

                damage_at_rp, downtime_rev_loss_at_rp = (
                    financial_model.frac_damage_to_restoration_cost_and_revenue_loss(
                        asset, frac_at_rp, "EUR"
                    )
                )

                # Damage is an exact linear scaling of the impact fraction (damage = tiv *
                # impact), so applying it to the mean impact is exact.
                mean_damage = tiv * distrib.mean_impact()

                # Downtime-driven revenue loss is a generally *nonlinear* function of the
                # damage fraction (an interpolated curve), so E[downtime(damage)] !=
                # downtime(E[damage]) in general. Compute it by integrating over the full
                # damage distribution (bin midpoints, plus the implicit zero-damage mass)
                # rather than applying the conversion to the scalar mean. Within each bin,
                # probability density is assumed constant (uniform), i.e. E[X | bin] ==
                # midpoint — the same assumption mean_impact() makes. But evaluating the
                # downtime curve at that midpoint, f(midpoint), only equals E[f(X) | bin]
                # exactly if the curve is linear *within* the bin; otherwise there is a
                # residual Jensen's-gap error from curve curvature across the bin, which
                # shrinks as bins narrow but isn't eliminated by this fix.
                bin_edges = distrib.impact_bin_edges
                bin_probs = distrib.probabilities
                bin_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2.0
                zero_prob = 1.0 - np.sum(bin_probs)
                sample_fracs = np.concatenate([[0.0], bin_midpoints])
                sample_probs = np.concatenate([[zero_prob], bin_probs])
                _, sample_downtime_rev_loss = (
                    financial_model.frac_damage_to_restoration_cost_and_revenue_loss(
                        asset, sample_fracs, "EUR"
                    )
                )
                mean_downtime_rev_loss = float(
                    np.sum(sample_downtime_rev_loss * sample_probs)
                )

                semi_std_damage = (
                    distrib.semi_standard_deviation()
                )  # already fractional (per unit TIV)

                results[
                    RiskQuantityKey(QuantityType.DAMAGE, asset, None, hazard_type)
                ] = Quantity(
                    values=None,
                    exceedance_curve=ExceedanceCurve(
                        _DRILLDOWN_EXCEEDANCE_PROBS,
                        damage_at_rp / tiv if tiv > 0.0 else damage_at_rp,
                    ),
                    mean=mean_damage / tiv if tiv > 0.0 else mean_damage,
                    semi_standard_deviation=semi_std_damage,
                )

                # REVENUE_LOSS from acute downtime (often zero when no downtime model is configured)
                rev_loss_at_rp = rev_loss_at_rp + np.maximum.accumulate(
                    downtime_rev_loss_at_rp
                )
                mean_rev_loss += mean_downtime_rev_loss

            if curves.disruption is not None:
                distrib, ec = curves.disruption
                frac_at_rp = np.maximum.accumulate(
                    ec.get_value(_DRILLDOWN_EXCEEDANCE_PROBS)
                )

                disruption_rev_loss_at_rp = (
                    financial_model.frac_disruption_to_revenue_loss(
                        asset, frac_at_rp, inputs.year, "EUR"
                    )
                )
                mean_disruption_rev_loss_arr = (
                    financial_model.frac_disruption_to_revenue_loss(
                        asset, np.array([distrib.mean_impact()]), inputs.year, "EUR"
                    )
                )

                rev_loss_at_rp = rev_loss_at_rp + np.maximum.accumulate(
                    disruption_rev_loss_at_rp
                )
                mean_rev_loss += float(mean_disruption_rev_loss_arr[0])

            if mean_rev_loss > 0.0 or np.any(rev_loss_at_rp > 0.0):
                results[
                    RiskQuantityKey(QuantityType.REVENUE_LOSS, asset, None, hazard_type)
                ] = Quantity(
                    values=None,
                    exceedance_curve=ExceedanceCurve(
                        _DRILLDOWN_EXCEEDANCE_PROBS,
                        rev_loss_at_rp / revenue if revenue > 0.0 else rev_loss_at_rp,
                    ),
                    mean=mean_rev_loss / revenue if revenue > 0.0 else mean_rev_loss,
                    semi_standard_deviation=0.0,
                )

    # --- Chronic hazards ---------------------------------------------------------
    # chronic_impacts_sorted already contains the monetised future-minus-historical delta
    # (computed by _build_chronic_arrays via frac_disruption_to_revenue_loss).
    # Chronic loss is a fixed annual amount; represent as a degenerate exceedance curve.
    for hazard_type in inputs.chronic_hazards_in_scope:
        chronic_arr = inputs.chronic_impacts_sorted[hazard_type]
        for idx, asset in enumerate(inputs.all_assets_list):
            delta = float(chronic_arr[idx])
            if delta == 0.0:
                continue
            revenue = asset_revenue[asset]
            delta_frac = delta / revenue if revenue > 0.0 else delta
            # P(annual loss >= delta) = 1, P(annual loss > delta) = 0 → two-point step curve
            ec_chronic = ExceedanceCurve(
                np.array([1.0, 0.0]), np.array([delta_frac, delta_frac])
            )
            results[
                RiskQuantityKey(QuantityType.REVENUE_LOSS, asset, None, hazard_type)
            ] = Quantity(
                values=None,
                exceedance_curve=ec_chronic,
                mean=delta_frac,
                semi_standard_deviation=0.0,
            )

    # --- Sum over all hazards per asset ------------------------------------------
    # Means are exact (linearity of expectation).
    # Exceedance-curve values are summed (additive; upper bound for independent hazards).
    # Semi-standard deviations combined in quadrature (independence assumption).
    ec_sum: dict[tuple[Asset, QuantityType], np.ndarray] = defaultdict(
        lambda: np.zeros(len(_DRILLDOWN_EXCEEDANCE_PROBS))
    )
    mean_sum: dict[tuple[Asset, QuantityType], float] = defaultdict(float)
    semi_std_sq_sum: dict[tuple[Asset, QuantityType], float] = defaultdict(float)

    for key, qty in results.items():
        if key.asset is None or key.quantity is None:
            continue
        k = (key.asset, key.quantity)
        ec_sum[k] += qty.exceedance_curve.get_value(_DRILLDOWN_EXCEEDANCE_PROBS)
        mean_sum[k] += qty.mean
        semi_std_sq_sum[k] += qty.semi_standard_deviation**2

    for (asset, quantity_type), ec_values in ec_sum.items():
        results[RiskQuantityKey(quantity_type, asset, None, None)] = Quantity(
            values=None,
            exceedance_curve=ExceedanceCurve(_DRILLDOWN_EXCEEDANCE_PROBS, ec_values),
            mean=mean_sum[(asset, quantity_type)],
            semi_standard_deviation=float(
                np.sqrt(semi_std_sq_sum[(asset, quantity_type)])
            ),
        )

    return results


def _summarise_results(
    all_results: dict[RiskQuantityKey, np.ndarray],
    asset_tiv: dict[Asset, float],
    asset_revenue: dict[Asset, float],
) -> dict[RiskQuantityKey, Quantity]:
    """Normalise per-event arrays by portfolio totals and build exceedance-curve summaries."""
    sum_tiv_by_aggregation_id: dict[Optional[str], float] = defaultdict(float)
    sum_revenue_by_aggregation_id: dict[Optional[str], float] = defaultdict(float)
    for asset, tiv in asset_tiv.items():
        sum_tiv_by_aggregation_id[asset.aggregation_id] += tiv
    for asset, revenue in asset_revenue.items():
        sum_revenue_by_aggregation_id[asset.aggregation_id] += revenue

    for k, v in all_results.items():
        if k.quantity == QuantityType.DAMAGE:
            all_results[k] = v / sum_tiv_by_aggregation_id[k.aggregation_id]
        elif k.quantity == QuantityType.REVENUE_LOSS:
            all_results[k] = v / sum_revenue_by_aggregation_id[k.aggregation_id]

    return_periods = np.array([10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0])
    quantiles = 1.0 - 1.0 / return_periods
    summary_stats: dict[RiskQuantityKey, Quantity] = {}
    for k, v in all_results.items():
        exceed = ExceedanceCurve(1.0 / return_periods, np.quantile(v, quantiles))
        mean = np.mean(v)
        # upside semi-variance is taken over all events (not only those above the mean),
        # consistent with ImpactDistrib.semi_standard_deviation
        semi_std = np.sqrt(np.mean(np.square(np.maximum(v - mean, 0.0))))
        summary_stats[k] = Quantity(
            values=v if k.hazard_type is None else None,
            exceedance_curve=exceed,
            mean=mean,
            semi_standard_deviation=semi_std,
        )
    return summary_stats


def aggregate_impacts(
    impacts: dict[ImpactKey, list[AssetImpactResult]],
    financial_model: FinancialModel,
    scenario: str,
    key_year: Optional[int],
    n_events: int = 50000,
    event_batch_sz: int = 1000,
    insurance_provider: Optional[InsuranceDataProvider] = None,
) -> dict[RiskQuantityKey, Quantity]:
    """Aggregate impacts over assets and hazards for a given scenario and year.
    For acute hazards, i.e. hazards associated with an event, a Monte Carlo approach is used whereby a large number of
    events is sampled, representing future possible years.
    In order to support correlation between assets and hazards, the concept of severity zones (SZ) is introduced. A severity
    zone is a geographical region where the assets within the region experience the same severity for a given event.
    A severity is a return period in years; the reciprocal of the severity is the event exceedance probability.
    It is emphasized that assets in the SZ do not experience the same hazard indicator value, only the same severity:
    For example for riverine inundation the severity zone could be a catchment. A severity of 250 years means that
    each asset in the catchment experiences a hazard indicator value with a 1/250 chance of being exceeded in a year,
    at the location of the asset. But for some assets a 250 year flood depth might be 1 m, for others 1 cm or 0 cm.

    The general approach of using severity zones is flexible enough to support several cases:
    1) Severity zones and severities supplied as an input (e.g. catastrophe model event sets, commercial or otherwise).
    2) Simple aggregation considering that all assets and hazards are uncorrelated, i.e. each asset has its own severity
    zone and the severities are independent between assets and hazards.
    3) Heuristic approaches whereby assets that are geographically close experience similar severities for the same event.

    In cases where severities refer to hazard indicator values, applying these to impacts is only correct if the impact
    is a non-decreasing function of the hazard indicator value (a common case). Otherwise, either a slightly more complex
    approach is needed or the approximation is accepted.

    Use of severity zones is perhaps the most natural fit for flood modelling, although can be treated as generic.
    The framework can be extended to model tropical cyclones for example, although arguably a less natural fit
    given approaches often concentrate on tropical cyclone tracks. Incorporating tracks may entail converting
    tracks to severities at each asset location: the severity zone is the asset location in such an approach.

    Args:
        impacts (Dict[ImpactKey, AssetImpactResult]): Impact results for each asset and hazard type.
        financial_model (FinancialModel): Financial model to convert impacts to financial losses.
    """
    # acute_impacted_assets: just those assets with non-zero acute impact for a given hazard type
    (
        all_assets,
        acute_impacted_assets,
        impacts_exceed_curves,
        chronic_hazards_in_scope,
    ) = _classify_impacts(impacts, scenario, key_year)
    all_assets_list = sorted(all_assets, key=lambda a: a.id if a.id is not None else "")
    # all_acute_impacted_assets: sorted list of all assets with any acute impact (i.e. from any hazard type)
    # impacts_exceed_curves_sorted: the corresponding ImpactDistribs and ExceedanceCurves
    # idx_in_all_acute_impacted_assets: index of asset in all_acute_impacted_assets, for assets impacted by the given hazard type
    (
        all_acute_impacted_assets,
        impacts_exceed_curves_sorted,
        idx_in_all_acute_impacted_assets,
    ) = _build_acute_structures(acute_impacted_assets, impacts_exceed_curves)
    # chronic impacts per hazard for all assets
    chronic_impacts_sorted = _build_chronic_arrays(
        chronic_hazards_in_scope,
        all_assets_list,
        impacts,
        scenario,
        key_year,
        financial_model,
    )
    logger.info("Created non-zero asset indices for each hazard type.")

    sim_inputs = _SimulationInputs(
        all_assets=all_assets,  # set of all assets
        all_assets_list=all_assets_list,  # sorted list of all assets
        all_acute_impacted_assets=all_acute_impacted_assets,
        impacts_exceed_curves_sorted=impacts_exceed_curves_sorted,  # impacts and exceedance curves for assets with acute impact
        # for hazard
        idx_in_all_acute_impacted_assets=idx_in_all_acute_impacted_assets,  # indices of assets with acute impact for hazard
        chronic_impacts_sorted=chronic_impacts_sorted,
        chronic_hazards_in_scope=chronic_hazards_in_scope,
        year=key_year if key_year is not None else 0,
    )
    asset_tiv = {
        asset: financial_model.financial_data_provider.total_insurable_value(
            asset, "EUR"
        )
        for asset in all_assets
    }
    asset_revenue = {
        asset: financial_model.financial_data_provider.revenue_attributable_to_asset(
            asset, "EUR"
        )
        for asset in all_assets
    }
    all_results = _run_simulation(
        sim_inputs,
        financial_model,
        asset_tiv,
        asset_revenue,
        n_events=n_events,
        event_batch_sz=event_batch_sz,
        insurance_provider=insurance_provider,
    )
    portfolio_results = _summarise_results(all_results, asset_tiv, asset_revenue)
    asset_results = _asset_level_drilldown(
        sim_inputs, financial_model, asset_tiv, asset_revenue
    )
    # Portfolio keys have asset=None; asset-level keys have a specific asset — no collision.
    return {**portfolio_results, **asset_results}


class HazardSeverities(NamedTuple):
    hazard_type: type[Hazard]
    inv_severities: np.ndarray
    """Inverse severities with shape (number of severity zones, number of events in batch)."""


class EventSeverityProvider(Protocol):
    def next_inv_severities_in_batch(
        self, n_events: int, generator: np.random.Generator
    ) -> Generator[HazardSeverities, None, None]:
        """Returns a Generator that gives the inverse severities for each hazard type for this
        batch of events.

        Args:
            n_events (int): Number of events in the batch.
            generator (np.random.Generator): Random number generator.

        Yields:
            HazardSeverities: The hazard type and its inverse severities for the batch.
        """
        ...

    def severity_zone_to_asset_indices(
        self, hazard_type: type[Hazard]
    ) -> list[list[int]]:
        """Returns a mapping from severity zone index to asset indices for a given hazard type."""
        ...


class ClaimPayment(Protocol):
    def __call__(
        self,
        loss: np.ndarray,
        idx_in_all_acute_impacted_assets: int,
        hazard_type: type[Hazard],
        impact_type: QuantityType,
    ) -> np.ndarray:
        """Insurer's payout (indemnity) for a loss, net of deductible and capped at limit,
        which are looked up for the asset of the given index. Name of index
        emphasizes that this is the index of the asset within the list of all assets
        potentially impacted by an event (i.e. acute-impacted)."""
        ...


class EventInsuranceProvider(Protocol):
    def next_claim_payments_in_batch(
        self, n_events: int, generator: np.random.Generator
    ) -> ClaimPayment:
        """Returns a function that gives the insurer's claim payment for a loss, for this
        batch of events.

        Args:
            n_events (int): Number of events in the batch.
            generator (np.random.Generator): Random number generator.

        Returns:
            ClaimPayment: Function providing the claim payment for a given loss.
        """


class SimpleEventInsuranceProvider(EventInsuranceProvider):
    def __init__(
        self,
        insurance: Optional[InsuranceDataProvider],
        financials: FinancialDataProvider,
        all_acute_impacted_assets: list[Asset],
    ):
        self._all_acute_impacted_assets = all_acute_impacted_assets
        self._insurance = insurance
        self._financials = financials

    def next_claim_payments_in_batch(
        self, n_events: int, generator: np.random.Generator
    ):
        insurance = self._insurance
        if insurance is None:
            return self._no_claim
        randoms = generator.random(
            size=(len(self._all_acute_impacted_assets), n_events),
            dtype=np.float32,
        )

        def claim_payment(
            loss: np.ndarray,
            idx_in_all_acute_impacted_assets: int,
            hazard_type: type[Hazard],
            impact_type: QuantityType,
        ) -> np.ndarray:
            """Insurer's payout net of deductible and capped at limit;
            indemnity or claim payment/net claim
            """
            asset = self._all_acute_impacted_assets[idx_in_all_acute_impacted_assets]
            info = insurance(asset, hazard_type, impact_type)
            is_insured = randoms[idx_in_all_acute_impacted_assets, :] > (
                1.0 - info.uptake
            )
            insured_value = (
                self._financials.total_insurable_value(asset, "EUR")
                if impact_type == QuantityType.DAMAGE
                else self._financials.revenue_attributable_to_asset(asset, "EUR")
            )
            deductible = insured_value * info.deductable
            limit = insured_value * info.limit
            claimed_loss = is_insured * loss
            return np.minimum(np.maximum(claimed_loss - deductible, 0), limit)

        return claim_payment

    def _no_claim(
        self,
        loss: np.ndarray,
        idx_in_all_acute_impacted_assets: int,
        hazard_type: type[Hazard],
        impact_type: QuantityType,
    ) -> np.ndarray:
        return np.zeros_like(loss)


class UncorrelatedEventSeverityProvider(EventSeverityProvider):
    def __init__(self, n_non_zero_assets_by_hazard: dict[type[Hazard], int]):
        self.n_severity_zones_by_hazard = n_non_zero_assets_by_hazard
        self.severity_zone_to_asset_indices_by_hazard = {
            hazard_type: [[i] for i in range(n_non_zero_assets)]
            for hazard_type, n_non_zero_assets in n_non_zero_assets_by_hazard.items()
        }

    def next_inv_severities_in_batch(
        self, n_events: int, generator: np.random.Generator
    ) -> Generator[HazardSeverities, None, None]:
        for hazard_type in self.n_severity_zones_by_hazard.keys():
            randoms = generator.random(
                size=(self.n_severity_zones_by_hazard[hazard_type], n_events),
                dtype=np.float32,
            )
            yield HazardSeverities(hazard_type, randoms)

    def severity_zone_to_asset_indices(
        self, hazard_type: type[Hazard]
    ) -> list[list[int]]:
        """Here there is one asset per severity zone for every hazard type."""
        return self.severity_zone_to_asset_indices_by_hazard[hazard_type]


class Events(object):
    def __init__(
        self,
        hazard_type: type[Hazard],
        event_id: np.ndarray,
        event_start: np.ndarray,
        event_end: np.ndarray,
        severity_zone: np.ndarray,
        severity: np.ndarray,
    ):
        """Representation of events based on severity zones. This is a geographical area such that all assets within the area
        have the same severity for a given event.

        Args:
            event_id (np.ndarray): Array of integer event identifiers.
            event_start (np.ndarray): Starts of events as DateTime64 array.
            event_end (np.ndarray): Ends of events as DateTime64 array.
            severities (List[np.ndarray]): List of arrays giving severities for each severity zone by hazard.
        """
        self.event_id = event_id
        self.event_start = event_start
        self.event_end = event_end
        self.severity_zones = severity_zone
        self.severity = severity
