from collections import defaultdict
from dataclasses import dataclass
import logging
from typing import Any, Callable, Generator, NamedTuple, Optional
from typing_extensions import Protocol

import numpy as np

from physrisk.kernel.event_stores import EventStore, FullStore, TailStore, tail_size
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
    """Aggregates per-event values by aggregation key.

    Values for the current batch of events are summed in a batch-sized working array per
    key (`batch`). With a store factory, flush() then adds each batch, once complete, to an
    EventStore per key (a store such as TailStore needs each event's total, not the
    separate contributions to it), and a 0-d value, the same in every event, is added to
    the store directly; contributors to each key are recorded. Without one, the aggregator
    only provides the batch's sums, discarded by flush()."""

    def __init__(
        self,
        key_provider: AggregationKeys,
        store_factory: Optional[Callable[[], EventStore]] = None,
    ):
        self.key_provider = key_provider
        self.store_factory = store_factory
        self.stores: dict[RiskQuantityKey, EventStore] = {}
        self.batch: dict[RiskQuantityKey, np.ndarray] = {}
        self.aggregation_pool_contribs: dict[RiskQuantityKey, set[ContributionKey]] = (
            defaultdict(set)
        )

    def aggregate(
        self,
        asset: Asset,
        hazard_type: Optional[type[Hazard]],
        quantity: QuantityType,
        values: np.ndarray | float,
    ):
        """Add values for the asset: an array to the events of the current batch, a 0-d
        value (only with a store factory) to every event."""
        values = np.asarray(values)
        for key in self.key_provider.get_aggregation_keys(asset, hazard_type, quantity):
            if values.ndim > 0:
                if key in self.batch:
                    self.batch[key] += values
                else:
                    self.batch[key] = np.array(values, dtype=float)
            if self.store_factory is None:
                if values.ndim == 0:
                    raise ValueError("A value for every event requires stores.")
                continue
            store = self.stores.get(key)
            if store is None:
                store = self.stores[key] = self.store_factory()
            if values.ndim == 0:
                store.add(slice(None), values)
            self.aggregation_pool_contribs[key].add(
                ContributionKey(
                    asset_id=asset.id, quantity=quantity, hazard_type=hazard_type
                )
            )

    def flush(self, events: slice):
        """Add the current batch's values, for the given events, to any stores, and start
        a new batch."""
        if self.store_factory is not None:
            for key, values in self.batch.items():
                self.stores[key].add(events, values)
        self.batch = {}


class PortfolioMeasureAccumulator(Protocol):
    """Calculates a measure for one portfolio (aggregation_id), gross or net of insurance,
    from the per-event values of its aggregated quantities."""

    def update(self, events: slice, values: dict[QuantityType, np.ndarray]) -> None:
        """Values for the events in `events`, a slice of range(n_events), as fractions of
        portfolio total insurable value (damage) or revenue (revenue loss), keyed by
        quantity type. Each array has the length of the slice, or is 0-d if the same for
        every event in it. Slices are supplied in order and do not overlap, but their sizes
        are not guaranteed (the same value for every event may be supplied in one call)."""
        ...

    def result(self) -> Any: ...


# (aggregation_id, mitigated, n_events) -> accumulator
PortfolioMeasureFactory = Callable[
    [Optional[str], bool, int], PortfolioMeasureAccumulator
]


class AggregationResults(NamedTuple):
    quantities: dict[RiskQuantityKey, Quantity]
    # (aggregation_id, mitigated) -> PortfolioMeasureAccumulator.result()
    measures: dict[tuple[Optional[str], bool], Any]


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

    asset_batch: Aggregator
    """Acute losses per (asset, quantity), summed over hazards, for the current batch of
    events only (no stores). Read to cap each asset's total at its total insurable value or
    revenue before adding it to `portfolio_total`; discarded at the end of each batch."""

    portfolio_by_hazard: Aggregator
    """Losses per (quantity, hazard, aggregation_id), summed over the assets of each
    portfolio, before capping, for all events (stored). Acute losses vary by event; chronic
    losses are the same in every event."""

    portfolio_total: Aggregator
    """Losses per (quantity, aggregation_id), summed over assets and hazards after capping
    each asset's total at its total insurable value or revenue, for all events (stored):
    each portfolio's total. The part of each asset's capped loss that is the same in every
    event is added once; the acute part, which varies by event, batch by batch."""

    def __init__(self, store_factory: Callable[[], EventStore]):
        self.asset_batch = Aggregator(ByAssetAggregationKeys())
        self.portfolio_by_hazard = Aggregator(
            HazardQuantityAggregationKeys(), store_factory
        )
        self.portfolio_total = Aggregator(PortfolioAggregationKeys(), store_factory)

    def flush(self, events: slice):
        """End of a batch of events: add its sums to the stores and start a new batch."""
        self.asset_batch.flush(events)
        self.portfolio_by_hazard.flush(events)
        self.portfolio_total.flush(events)

    def results(self, mitigated: bool) -> dict[RiskQuantityKey, EventStore]:
        """Stores of `portfolio_by_hazard` and `portfolio_total`, keyed with the variant (mitigated)."""
        stores = {**self.portfolio_by_hazard.stores, **self.portfolio_total.stores}
        return {k._replace(mitigated=mitigated): v for k, v in stores.items()}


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
    store_factory: Optional[Callable[[], EventStore]] = None,
    measure_factory: Optional[PortfolioMeasureFactory] = None,
) -> tuple[dict[RiskQuantityKey, EventStore], dict[tuple[Optional[str], bool], Any]]:
    """Run Monte Carlo simulation; return the per-event impacts keyed by RiskQuantityKey,
    each held in an EventStore, and any portfolio measures, keyed by (aggregation_id,
    mitigated).
    Gross (unmitigated) losses are always returned. If an insurance provider is supplied,
    losses net of insurance claim payments are also returned, keyed with mitigated=True;
    these are computed from the same sampled events as the gross losses."""
    severity_provider = UncorrelatedEventSeverityProvider(
        {h: len(v) for h, v in inputs.idx_in_all_acute_impacted_assets.items()}
    )
    generator = np.random.default_rng(seed=111)
    insurance_generator = np.random.default_rng(seed=222)

    if store_factory is None:
        store_factory = _tail_store_factory(n_events)
    gross_aggs = _SimulationAggregators(store_factory)
    net_aggs = (
        _SimulationAggregators(store_factory)
        if insurance_provider is not None
        else None
    )
    all_aggs = [gross_aggs] + ([net_aggs] if net_aggs is not None else [])
    divisor = _portfolio_divisors(asset_tiv, asset_revenue)

    logger.info(
        f"Starting to aggregate impacts for {n_events} events, in batches of {event_batch_sz}, "
        f"for {len(inputs.all_acute_impacted_assets)} assets."
    )

    event_insurance_provider = SimpleEventInsuranceProvider(
        insurance_provider,
        financial_model.financial_data_provider,
        inputs.all_acute_impacted_assets,
    )

    caps = [
        (QuantityType.DAMAGE, asset_tiv),
        (QuantityType.REVENUE_LOSS, asset_revenue),
        (QuantityType.COSTS_INCREASE, asset_revenue),
    ]
    # Chronic impacts are one value per asset, the same in every event, and apply to
    # revenue loss only (not mitigated by insurance). Capped per-asset totals are split
    # into a part that is the same in every event and an acute part, which varies by
    # event and is non-negative. With acute loss a >= 0, chronic loss c and cap:
    #   min(a + c, cap) = min(c, cap) + min(a, max(cap - c, 0))
    # The first part is aggregated once here, as a scalar, for every asset (which also
    # registers zero-loss assets as portfolio contributors); the second, for assets with
    # acute impacts, in each batch of events.
    chronic_hazards = list(inputs.chronic_hazards_in_scope)
    chronic_by_asset = {
        asset: [float(inputs.chronic_impacts_sorted[h][idx]) for h in chronic_hazards]
        for idx, asset in enumerate(inputs.all_assets_list)
    }
    # (asset, quantity) -> cap on the acute part, max(cap - c, 0)
    acute_caps: dict[tuple[Asset, QuantityType], float] = {}
    acute_assets = set(inputs.all_acute_impacted_assets)
    for aggs in all_aggs:
        for asset in inputs.all_assets_list:
            for hazard_type, chronic_impact in zip(
                chronic_hazards, chronic_by_asset[asset]
            ):
                aggs.portfolio_by_hazard.aggregate(
                    asset, hazard_type, QuantityType.REVENUE_LOSS, chronic_impact
                )
            for qt, cap in caps:
                chronic = (
                    sum(chronic_by_asset[asset], 0.0)
                    if qt == QuantityType.REVENUE_LOSS
                    else 0.0
                )
                aggs.portfolio_total.aggregate(
                    asset, None, qt, np.minimum(chronic, cap[asset])
                )
                if asset in acute_assets:
                    acute_caps[(asset, qt)] = float(
                        np.maximum(cap[asset] - chronic, 0.0)
                    )

    # portfolio measures, from each portfolio's per-event values: portfolios without
    # acute-impacted assets have the same values in every event, so are updated once
    quantity_types = [qt for qt, _ in caps]
    aggregation_ids = sorted(
        {a.aggregation_id for a in inputs.all_assets_list},
        key=lambda aggregation_id: aggregation_id or "",
    )
    acute_aggregation_id_set = {
        a.aggregation_id for a in inputs.all_acute_impacted_assets
    }
    acute_aggregation_ids = [
        aggregation_id
        for aggregation_id in aggregation_ids
        if aggregation_id in acute_aggregation_id_set
    ]
    accumulators: list[
        tuple[_SimulationAggregators, dict[Optional[str], PortfolioMeasureAccumulator]]
    ] = []
    if measure_factory is not None:
        for aggs in all_aggs:
            mitigated = aggs is net_aggs
            accs = {
                aggregation_id: measure_factory(aggregation_id, mitigated, n_events)
                for aggregation_id in aggregation_ids
            }
            for aggregation_id in aggregation_ids:
                if aggregation_id not in acute_aggregation_id_set:
                    accs[aggregation_id].update(
                        slice(0, n_events),
                        _portfolio_values(
                            aggs.portfolio_total,
                            aggregation_id,
                            quantity_types,
                            divisor,
                        ),
                    )
            accumulators.append((aggs, accs))

    # for a batch of events
    for event_start in range(0, n_events, event_batch_sz):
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
                            aggs.portfolio_by_hazard.aggregate(
                                asset, hazard_type, qt, val
                            )
                            # aggregated impacts for batch of events for (asset, quantity) combinations - more combinations, but only for the batch
                            aggs.asset_batch.aggregate(asset, hazard_type, qt, val)

        for aggs in all_aggs:
            # cap per-asset totals (aggregated over hazards) at TIV / revenue: the acute
            # part, for this batch (the part the same in every event is handled above)
            for qt, _ in caps:
                for asset in inputs.all_acute_impacted_assets:
                    acute = aggs.asset_batch.batch.get(
                        RiskQuantityKey(quantity=qt, asset=asset), np.array(0.0)
                    )
                    # per-event values for this batch (an array even if 0-d, e.g. where
                    # an asset has no loss of this type: 0-d would mean every event)
                    aggs.portfolio_total.aggregate(
                        asset,
                        None,
                        qt,
                        np.broadcast_to(
                            np.minimum(acute, acute_caps[(asset, qt)]),
                            (event_end - event_start,),
                        ),
                    )

        events = slice(event_start, event_end)
        for aggs, accs in accumulators:
            for aggregation_id in acute_aggregation_ids:
                accs[aggregation_id].update(
                    events,
                    _portfolio_values(
                        aggs.portfolio_total,
                        aggregation_id,
                        quantity_types,
                        divisor,
                        batch=True,
                    ),
                )
        for aggs in all_aggs:
            aggs.flush(events)

        if (event_end // event_batch_sz) % 20 == 0:
            logger.info(f"Processed {event_end} events out of {n_events}.")

    # return combined by-hazard and capped 'total' results (one 'total' per portfolio, i.e. per aggregation_id)
    all_results = gross_aggs.results(mitigated=False)
    if net_aggs is not None:
        all_results.update(net_aggs.results(mitigated=True))
    measures = {
        (aggregation_id, aggs is net_aggs): acc.result()
        for aggs, accs in accumulators
        for aggregation_id, acc in accs.items()
    }
    return all_results, measures


def _tail_store_factory(n_events: int) -> Callable[[], EventStore]:
    # enough of the largest values for the shortest return period
    n_kept = tail_size(n_events, 1.0 - 1.0 / float(np.min(_PORTFOLIO_RETURN_PERIODS)))
    return lambda: TailStore(n_events, n_kept)


def _portfolio_divisors(
    asset_tiv: dict[Asset, float], asset_revenue: dict[Asset, float]
) -> Callable[[Optional[QuantityType], Optional[str]], float]:
    """Divisor that expresses a quantity aggregated over a portfolio as a fraction of the
    portfolio's total insurable value (damage) or revenue (revenue loss)."""
    sum_tiv: dict[Optional[str], float] = defaultdict(float)
    sum_revenue: dict[Optional[str], float] = defaultdict(float)
    for asset, tiv in asset_tiv.items():
        sum_tiv[asset.aggregation_id] += tiv
    for asset, revenue in asset_revenue.items():
        sum_revenue[asset.aggregation_id] += revenue

    def divisor(quantity: Optional[QuantityType], aggregation_id: Optional[str]):
        if quantity == QuantityType.DAMAGE:
            return sum_tiv[aggregation_id]
        if quantity == QuantityType.REVENUE_LOSS:
            return sum_revenue[aggregation_id]
        return 1.0

    return divisor


def _portfolio_values(
    portfolio_total: Aggregator,
    aggregation_id: Optional[str],
    quantity_types: list[QuantityType],
    divisor: Callable[[Optional[QuantityType], Optional[str]], float],
    batch: bool = False,
) -> dict[QuantityType, np.ndarray]:
    """A portfolio's per-event values, as fractions of portfolio totals: for the current
    batch of events, or (0-d) the part that is the same in every event."""
    values: dict[QuantityType, np.ndarray] = {}
    for qt in quantity_types:
        key = RiskQuantityKey(quantity=qt, aggregation_id=aggregation_id)
        store = portfolio_total.stores.get(key)
        value = np.array(store.constant if store is not None else 0.0)
        batch_values = portfolio_total.batch.get(key) if batch else None
        if batch_values is not None:
            value = value + batch_values
        values[qt] = value / divisor(qt, aggregation_id)
    return values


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


_PORTFOLIO_RETURN_PERIODS = np.array([10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0])


def _summarise_results(
    all_results: dict[RiskQuantityKey, EventStore],
    asset_tiv: dict[Asset, float],
    asset_revenue: dict[Asset, float],
) -> dict[RiskQuantityKey, Quantity]:
    """Build exceedance-curve summaries from the per-event stores, as fractions of
    portfolio totals."""
    divisor = _portfolio_divisors(asset_tiv, asset_revenue)
    quantiles = 1.0 - 1.0 / _PORTFOLIO_RETURN_PERIODS
    summary_stats: dict[RiskQuantityKey, Quantity] = {}
    n_approximate = 0
    for k, store in all_results.items():
        d = divisor(k.quantity, k.aggregation_id)
        semi_std, approximate = store.semi_standard_deviation()
        n_approximate += approximate
        values = store.event_values() if k.hazard_type is None else None
        summary_stats[k] = Quantity(
            values=values / d if values is not None else None,
            exceedance_curve=ExceedanceCurve(
                1.0 / _PORTFOLIO_RETURN_PERIODS, store.quantiles(quantiles) / d
            ),
            mean=store.mean() / d,
            semi_standard_deviation=semi_std / d,
            semi_standard_deviation_approximate=approximate,
        )
    if n_approximate > 0:
        logger.info(
            f"Semi-standard deviation is approximate (a lower bound) for {n_approximate} "
            f"of {len(all_results)} aggregated quantities."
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
    retain_event_values: bool = False,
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

    Portfolio-level results summarise the simulated per-event losses. By default only the
    largest losses are kept for each result (enough for the return periods reported), so
    memory does not grow with the number of events times the number of portfolios; the
    semi-standard deviation is then exact where losses are sparse and otherwise flagged
    as approximate. With retain_event_values, every event's loss is kept and returned in
    Quantity.values.

    Args:
        impacts (Dict[ImpactKey, AssetImpactResult]): Impact results for each asset and hazard type.
        financial_model (FinancialModel): Financial model to convert impacts to financial losses.
        retain_event_values (bool): Keep every event's loss for portfolio-level results.
    """
    return aggregate_impacts_with_measures(
        impacts,
        financial_model,
        scenario,
        key_year,
        n_events=n_events,
        event_batch_sz=event_batch_sz,
        insurance_provider=insurance_provider,
        retain_event_values=retain_event_values,
    ).quantities


def aggregate_impacts_with_measures(
    impacts: dict[ImpactKey, list[AssetImpactResult]],
    financial_model: FinancialModel,
    scenario: str,
    key_year: Optional[int],
    n_events: int = 50000,
    event_batch_sz: int = 1000,
    insurance_provider: Optional[InsuranceDataProvider] = None,
    retain_event_values: bool = False,
    measure_factory: Optional[PortfolioMeasureFactory] = None,
) -> AggregationResults:
    """As aggregate_impacts, also calculating a measure for each portfolio (aggregation_id),
    gross and, if an insurance provider is supplied, net of insurance, from accumulators
    created by measure_factory and updated with each batch of the portfolio's per-event
    values."""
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
    all_results, measures = _run_simulation(
        sim_inputs,
        financial_model,
        asset_tiv,
        asset_revenue,
        n_events=n_events,
        event_batch_sz=event_batch_sz,
        insurance_provider=insurance_provider,
        store_factory=(lambda: FullStore(n_events)) if retain_event_values else None,
        measure_factory=measure_factory,
    )
    portfolio_results = _summarise_results(all_results, asset_tiv, asset_revenue)
    asset_results = _asset_level_drilldown(
        sim_inputs, financial_model, asset_tiv, asset_revenue
    )
    # Portfolio keys have asset=None; asset-level keys have a specific asset — no collision.
    return AggregationResults({**portfolio_results, **asset_results}, measures)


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
