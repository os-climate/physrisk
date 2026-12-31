from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from physrisk.kernel.impact_distrib import (
    EmptyImpactDistrib,
    ImpactDistrib,
    ImpactType,
    PlaceholderImpactDistrib,
)

from ..kernel.assets import Asset
from ..kernel.calculation import (
    alternate_programmatic_models_scores,
    get_default_hazard_model,
)
from ..kernel.financial_model import DefaultFinancialModel
from ..kernel.hazard_model import HazardModel
from ..kernel.impact import calculate_impacts
from ..kernel.vulnerability_model import (
    CascadingVulnerabilityModelSelector,
    VulnerabilityModelSelector,
)


class Aggregator(ABC):
    @abstractmethod
    def get_aggregation_keys(self, asset: Asset, impact: ImpactDistrib) -> list: ...


class DefaultAggregator(Aggregator):
    def get_aggregation_keys(self, asset: Asset, impact: ImpactDistrib) -> list:
        return [(impact.hazard_type.__name__), ("root")]


class LossModel:
    def __init__(
        self,
        hazard_model: HazardModel | None = None,
        vulnerability_model_selector: VulnerabilityModelSelector | None = None,
    ):
        self.hazard_model = (
            get_default_hazard_model() if hazard_model is None else hazard_model
        )
        self.vulnerability_model_selector = (
            CascadingVulnerabilityModelSelector(
                CascadingVulnerabilityModelSelector.index_models(
                    alternate_programmatic_models_scores()
                )
            )
            if vulnerability_model_selector is None
            else vulnerability_model_selector
        )

    """Calculates the financial impact on a list of assets."""

    def get_financial_impacts(
        self,
        assets: Sequence[Asset],
        *,
        financial_model: DefaultFinancialModel,
        scenario: str,
        year: int,
        aggregator: Aggregator | None = None,
        currency: str = "EUR",
        sims: int = 100000,
    ):
        if aggregator is None:
            aggregator = DefaultAggregator()

        aggregation_pools: dict[str, np.ndarray] = {}

        results = calculate_impacts(
            assets,
            self.hazard_model,
            self.vulnerability_model_selector,
            scenarios=[scenario],
            years=[year],
        )
        # the impacts in the results are either fractional damage or a fractional disruption

        rg = np.random.Generator(np.random.MT19937(seed=111))

        for impact_key, impact_values in results.items():
            for result in impact_values:
                # look up keys for results
                impact = result.impact
                if isinstance(impact, (EmptyImpactDistrib, PlaceholderImpactDistrib)):
                    continue
                keys = aggregator.get_aggregation_keys(impact_key.asset, impact)
                # transform units of impact into currency for aggregation

                # Monte-Carlo approach: note that if correlations of distributions are simple and
                # model is otherwise linear then calculation by closed-form expression is preferred
                impact_samples = self.uncorrelated_samples(impact, sims, rg)

                if impact.impact_type == ImpactType.damage:
                    loss, _ = (
                        financial_model.frac_damage_to_restoration_cost_and_revenue_loss(
                            impact_key.asset, impact_samples, currency
                        )
                    )
                else:  # impact.impact_type == ImpactType.disruption:
                    loss = financial_model.frac_disruption_to_revenue_loss(
                        impact_key.asset, impact_samples, year, currency
                    )

                for key in keys:
                    if key not in aggregation_pools:
                        aggregation_pools[key] = np.zeros(sims)
                    aggregation_pools[key] += loss  # type: ignore

        measures = {}
        percentiles = [0, 10, 20, 40, 60, 80, 90, 95, 97.5, 99, 99.5, 99.9]
        for key, loss in aggregation_pools.items():
            measures[key] = {
                "percentiles": percentiles,
                "percentile_values": np.percentile(loss, percentiles),
                "mean": np.mean(loss),
            }

        return measures

    def uncorrelated_samples(
        self, impact: ImpactDistrib, samples: int, generator: np.random.Generator
    ) -> np.ndarray:
        return impact.to_exceedance_curve().get_samples(generator.uniform(size=samples))
