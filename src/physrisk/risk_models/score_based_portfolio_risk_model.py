import statistics
from collections import defaultdict

from physrisk.api.v1.impact_req_resp import (
    RiskMeasureDefinition,
    ScoreBasedRiskMeasureDefinition,
)
from physrisk.api.v1.scoring_schemes import Category
from physrisk.kernel.financial_model import FinancialDataProvider
from physrisk.kernel.hazards import Hazard
from physrisk.kernel.impact import AssetImpactResult, ImpactKey
from physrisk.kernel.risk import (
    Measure,
    MeasureKey,
    PortfolioRiskMeasureCalculator,
    Quantity,
    RiskQuantityKey,
)


class AveragingAssetBasedPortfolioRiskMeasureCalculator(PortfolioRiskMeasureCalculator):
    """Calculates portfolio score-based risk measures from asset-level score-based risk measures only.
    This is a simple but limited approach. For a more robust approach see portfolio_risk_model
    module."""

    def __init__(self):
        self._definition = ScoreBasedRiskMeasureDefinition(
            hazard_types=[],
            values=[],
            underlying_measures=[
                RiskMeasureDefinition(
                    measure_id="average_asset_score",
                    label="Average asset score.",
                    description=("Average asset score."),
                    units="",
                )
            ],
        )

    def get_definition(
        self, hazard_type: type[Hazard] | None = None, mitigated: bool = False
    ):
        # no measure is calculated net of mitigation
        return None if mitigated else self._definition

    def calculate_risk_measures(
        self,
        financial_data_provider: FinancialDataProvider,
        asset_level_measures: dict[MeasureKey, Measure] | None = None,
        impacts: dict[ImpactKey, list[AssetImpactResult]] | None = None,
        include_mitigated: bool = False,
    ) -> tuple[
        dict[MeasureKey, Measure],
        dict[tuple[str, int | None], dict[RiskQuantityKey, Quantity]],
    ]:
        if impacts is None:
            impacts = {}
        if asset_level_measures is None:
            asset_level_measures = {}
        portfolio_measures: dict[MeasureKey, Measure] = {}
        measure_by_year_scen_agg: dict[
            tuple[str, int | None, str | None], list[MeasureKey]
        ] = defaultdict(list)
        for mk in asset_level_measures:
            aggregation_id = mk.asset.aggregation_id if mk.asset is not None else None
            measure_by_year_scen_agg[(mk.scenario, mk.year, aggregation_id)].append(mk)
        for (scenario, year, aggregation_id), v in measure_by_year_scen_agg.items():
            scores = [float(asset_level_measures[m].score) for m in v]
            average_score = statistics.mean(s for s in scores if s > 0)
            portfolio_measures[
                MeasureKey(None, scenario, year, None, None, aggregation_id)
            ] = Measure(
                score=Category(round(average_score)),
                measure_0=average_score,
                definition=self._definition,
            )
        return portfolio_measures, {}

    def asset_level_measures_required(self):
        return True

    def portfolio_quantities_required(self):
        return False
