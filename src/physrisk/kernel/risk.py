from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import (
    Any,
    NamedTuple,
    Protocol,
)

import numpy as np
import numpy.typing as npt

from physrisk.api.v1.impact_req_resp import ScoreBasedRiskMeasureDefinition
from physrisk.kernel.assets import Asset
from physrisk.kernel.curve import ExceedanceCurve
from physrisk.kernel.financial_model import (
    EqualDistributionFinancialDataProvider,
    FinancialDataProvider,
)
from physrisk.kernel.hazard_model import HazardModel
from physrisk.kernel.hazards import Hazard
from physrisk.kernel.impact import (
    AssetImpactResult,
    ImpactKey,
    calculate_impacts,
)
from physrisk.kernel.vulnerability_model import VulnerabilityModelSelector

# from asyncio import ALL_COMPLETED
# import concurrent.futures


Impact = dict[tuple[Asset, type], AssetImpactResult]  # the key is (Asset, Hazard type)

# portfolio_quantities keyed by (scenario, year) then by RiskQuantityKey
PortfolioQuantities = dict[tuple[str, int | None], dict["RiskQuantityKey", "Quantity"]]


class BatchId(NamedTuple):
    scenario: str
    key_year: int | None


class QuantityType(str, Enum):
    DAMAGE = "damage"  # damage as a fraction of total insurable value
    REVENUE_LOSS = "revenue_loss"  # loss of revenue as a fraction of revenue
    COSTS_INCREASE = "cost_increase"  # increase in costs as a fraction of revenue
    TIV = "tiv"  # total insurable value
    REVENUE = "revenue"  # revenue


class RiskQuantityKey(NamedTuple):
    quantity: QuantityType | None = None
    asset: Asset | None = None
    aggregation_id: str | None = None
    hazard_type: type[Hazard] | None = None
    # True for quantities net of mitigation (e.g. insurance claim payments); False for gross
    mitigated: bool = False


@dataclass(frozen=True)
class Quantity:
    # per-event values, if retained; a 0-d array (scalar) if the same in every event
    values: npt.NDArray[np.floating[Any]] | None
    exceedance_curve: ExceedanceCurve
    mean: float
    semi_standard_deviation: float
    # True if the semi-standard deviation is approximate (a lower bound), as calculated
    # from only the largest per-event values
    semi_standard_deviation_approximate: bool = False
    # percentiles: npt.NDArray[np.floating[Any]]
    # percentile_values: npt.NDArray[np.floating[Any]]


class MeasureKey(NamedTuple):
    """Key for risk measures:
    asset can be None for measures aggregated over assets (i.e. portfolio-level);
    the hazard_type can be None for measures aggregated over hazard types;
    scenario is required; year should be None for the historical scenario;
    hazard_indicator_id can be used to distinguish between different hazard indicators for the same hazard type,
    e.g. for ChronicHeat, multiple hazard indicators may be used to capture different mechanisms of impact.
    aggregation_id identifies the sub-portfolio (asset 'aggregation_id') a portfolio-level measure belongs to;
    None for asset-level measures and for the pooled portfolio total.
    mitigated is True for measures calculated net of mitigation (e.g. insurance claim payments).
    """

    asset: Asset | None
    scenario: str
    year: int | None
    hazard_type: type[Hazard] | None
    hazard_indicator_id: str | None = None
    aggregation_id: str | None = None
    mitigated: bool = False


@dataclass
class Measure:
    score: int
    measure_0: float
    definition: ScoreBasedRiskMeasureDefinition  # reference to single instance of ScoreBasedRiskMeasureDefinition
    measure_1: float | None = None


class PortfolioRiskMeasureCalculator(Protocol):
    """Class to calculate portfolio-level score-based risk measures, either
    from a set of asset-level score-based risk measures or from asset-level impacts
    and financial data.
    """

    def get_definition(
        self, hazard_type: type[Hazard] | None = None, mitigated: bool = False
    ) -> ScoreBasedRiskMeasureDefinition | None:
        """Definition of the portfolio-level measure. If mitigated is True, the definition of the
        measure calculated net of mitigation (e.g. insurance claim payments), or None if no such
        measure is calculated."""
        ...

    def calculate_risk_measures(
        self,
        financial_data_provider: FinancialDataProvider,
        asset_level_measures: dict[MeasureKey, Measure] | None = None,
        impacts: dict[ImpactKey, list[AssetImpactResult]] | None = None,
        include_mitigated: bool = False,
    ) -> tuple[dict[MeasureKey, Measure], PortfolioQuantities]:
        """Calculate portfolio-level measures. If include_mitigated is True, measures and quantities
        calculated net of mitigation (e.g. insurance claim payments) are also returned, where the
        calculator supports this."""
        ...

    def asset_level_measures_required(self) -> bool: ...

    def portfolio_quantities_required(self) -> bool: ...


class NullAssetBasedPortfolioRiskMeasureCalculator(PortfolioRiskMeasureCalculator):
    """Calculates portfolio score-based risk measures from asset-level score-based risk measures only."""

    def get_definition(
        self, hazard_type: type[Hazard] | None = None, mitigated: bool = False
    ):
        if mitigated:
            return None
        return ScoreBasedRiskMeasureDefinition(
            hazard_types=[], values=[], underlying_measures=[]
        )

    def calculate_risk_measures(
        self,
        financial_data_provider: FinancialDataProvider,
        asset_level_measures: dict[MeasureKey, Measure] | None = None,
        impacts: dict[ImpactKey, list[AssetImpactResult]] | None = None,
        include_mitigated: bool = False,
    ) -> tuple[dict[MeasureKey, Measure], PortfolioQuantities]:
        if impacts is None:
            impacts = {}
        if asset_level_measures is None:
            asset_level_measures = {}
        return {}, {}

    def asset_level_measures_required(self) -> bool:
        return True

    def portfolio_quantities_required(self) -> bool:
        return False


class RiskModel:
    """Base class for a risk model.

    That is, a calculation of risk that makes use of hazard and vulnerability models).
    """

    def __init__(
        self,
        hazard_model: HazardModel,
        vulnerability_model_selector: VulnerabilityModelSelector,
    ):
        """Initialize a RiskModel instance.

        Parameter:
            hazard_model (HazardModel): The hazard model to be used for risk calculations.
            vulnerability_model_selector (VulnerabilityModelSelector): Selects applicable models for each asset.

        """
        self._hazard_model = hazard_model
        self._vulnerability_model_selector = vulnerability_model_selector

    def calculate_risk_measures(
        self,
        assets: Sequence[Asset],
        prosp_scens: Sequence[str],
        years: Sequence[int],
        financial_data_provider: FinancialDataProvider,
        include_mitigated: bool = False,
    ):
        """Calculate risk measures for a set of assets, scenarios, and years."""

    def _calculate_all_impacts(
        self,
        assets: Sequence[Asset],
        prosp_scens: Sequence[str],
        years: Sequence[int],
        include_histo: bool = False,
    ):
        # ensure "historical" is present, e.g. needed for risk measures
        scenarios = list(
            set(["historical"] + list(prosp_scens)) if include_histo else prosp_scens
        )
        impact_results = calculate_impacts(
            assets,
            self._hazard_model,
            self._vulnerability_model_selector,
            scenarios=scenarios,
            years=years,
        )
        return impact_results


class RiskMeasureCalculator(Protocol):
    def calc_measure(
        self,
        hazard_type: type[Hazard],
        base_impacts: Sequence[AssetImpactResult],
        impacts: Sequence[AssetImpactResult],
    ) -> Measure | dict[str | None, Measure]:
        """Calculate the Measure (score-based risk measure) for the hazard,
        given the set of base (i.e. historical) and future asset-level impacts.
        Most often there may be a single impact for a given type of hazard, but in general
        there can be multiple corresponding to different vulnerability models.

        Args:
            hazard_type (Type[Hazard]): Hazard type.
            base_impacts (Sequence[AssetImpactResult]): Historical asset-level impacts.
            impacts (Sequence[AssetImpactResult]): Future asset-level impacts. The historical
            and future impacts are aligned by the generating vulnerability model (with unique hazard indicator ID),
            allowing these to be zipped and compared as required.

        Returns:
            Measure | dict[str, Measure]: Single score-based risk measures, or a dictionary
            of score-based risk measures keyed by a hazard indicator ID, for cases where
            drill-down by hazard indicator is desired.
        """
        ...

    def get_definition(
        self, hazard_type: type[Hazard], hazard_indicator_id: str | None = None
    ) -> ScoreBasedRiskMeasureDefinition: ...

    def supported_hazards(self) -> set[type]: ...

    def aggregate_risk_measures(
        self,
        measures: dict[MeasureKey, Measure],
        assets: Sequence[Asset],
        prosp_scens: Sequence[str],
        years: Sequence[int],
    ) -> dict[MeasureKey, Measure]:
        """The RiskMeasureCalculator can aggregate child hazards into parent hazards
        or proxy one hazard to another. If no aggregation or proxying is needed, the measures
        input is returned unchanged.

        Args:
            measures (Dict[MeasureKey, Measure]): Score-based risk measures.
            prosp_scens (Sequence[str]): Requested prospective scenarios.
            years (Sequence[int]): Requested prospective years.

        Returns:
            Dict[MeasureKey, Measure]: Aggregated or proxied score-based risk measures.
        """
        return measures


class RiskMeasuresFactory(Protocol):
    """Protocol for selecting risk measure calculators."""

    def asset_calculators(
        self, use_case_id: str
    ) -> dict[type[Asset], RiskMeasureCalculator]:
        """Get risk measure calculators for asset types.

        Args:
            use_case_id (Optional[str]): Optional use case ID to filter calculators.

        """

    def portfolio_calculator(self, use_case_id: str) -> PortfolioRiskMeasureCalculator:
        pass


class PortfolioRiskModel(RiskModel):
    """Risk model that calculates risk measures at asset and portfolio level."""

    def __init__(
        self,
        hazard_model: HazardModel,
        vulnerability_model_selector: VulnerabilityModelSelector,
        measure_calculators: dict[type[Asset], RiskMeasureCalculator],
        portfolio_measure_calculator: PortfolioRiskMeasureCalculator = NullAssetBasedPortfolioRiskMeasureCalculator(),
    ):
        """Risk model that calculates risk measures at asset level and portfolio level.

        Args:
            hazard_model (HazardModel): The hazard model.
            vulnerability_model_selector (VulnerabilityModelSelector): Selects applicable models for each asset.
            measure_calculators (Dict[type, RiskMeasureCalculator]): Risk measure calculators for asset types.
            portfolio_measure_calculator (PortfolioRiskMeasureCalculator): Risk measure calculator for portfolio-level measures.
        """
        super().__init__(hazard_model, vulnerability_model_selector)
        self.asset_level_measures_required = (
            portfolio_measure_calculator.asset_level_measures_required
        )
        self.portfolio_quantities_required = (
            portfolio_measure_calculator.portfolio_quantities_required
        )
        self._asset_level_measure_calculators = measure_calculators
        self._portfolio_measure_calculator = portfolio_measure_calculator

    def calculate_impacts(
        self, assets: Sequence[Asset], prosp_scens: Sequence[str], years: Sequence[int]
    ):
        impacts = self._calculate_all_impacts(assets, prosp_scens, years)
        return impacts

    def populate_measure_definitions(
        self,
        assets: Sequence[Asset],
        hazard_type_indicators: dict[type[Hazard], set[str]] | None = None,
        include_mitigated: bool = False,
    ) -> tuple[
        dict[type[Hazard], list[str]],
        dict[ScoreBasedRiskMeasureDefinition, str],
        dict[tuple[type[Hazard], str], list[str]],
    ]:
        # the identifiers of the score-based risk measures used for each asset, for each hazard type
        if hazard_type_indicators is None:
            hazard_type_indicators = {}
        measure_ids_for_hazard: dict[type[Hazard], list[str]] = {}
        measure_ids_for_hazard_drilldown: dict[tuple[type[Hazard], str], list[str]] = {}
        # one
        calcs_by_asset = [self._calculator_for_asset(asset) for asset in assets]
        # match to specific asset and if no match then use the generic calculator assigned to Asset
        used_calcs = {c for c in calcs_by_asset if c is not None}

        all_supported_hazards = {h for c in used_calcs for h in c.supported_hazards()}
        # get all measures
        measure_id_lookup = {
            cal: f"measure_{i}"
            for (i, cal) in enumerate(
                sorted(
                    {
                        item
                        for item in (
                            cal.get_definition(
                                hazard_type=hazard_type,
                                hazard_indicator_id=hazard_indicator_id,
                            )
                            for hazard_type in all_supported_hazards
                            for hazard_indicator_id in (
                                sorted(hazard_type_indicators.get(hazard_type, set()))
                                + [None]
                            )
                            for cal in used_calcs
                        )
                        if item is not None
                    },
                    key=lambda c: min(c.hazard_types),
                )
            )
        }

        if not isinstance(
            self._portfolio_measure_calculator,
            NullAssetBasedPortfolioRiskMeasureCalculator,
        ):
            definition = self._portfolio_measure_calculator.get_definition()
            if definition is not None:
                measure_id_lookup[definition] = "portfolio_measure_0"
            # measure net of mitigation, if requested, is distinguished by its own measure ID
            if include_mitigated:
                mitigated_definition = (
                    self._portfolio_measure_calculator.get_definition(mitigated=True)
                )
                if mitigated_definition is not None:
                    measure_id_lookup[mitigated_definition] = (
                        "portfolio_measure_0_mitigated"
                    )

        def get_measure_id(
            measure_calc: RiskMeasureCalculator | None,
            hazard_type: type[Hazard],
            hazard_indicator_id: str | None = None,
        ):
            if measure_calc is None:
                return "na"
            measure = measure_calc.get_definition(
                hazard_type=hazard_type, hazard_indicator_id=hazard_indicator_id
            )
            return measure_id_lookup[measure] if measure is not None else "na"

        for hazard_type in all_supported_hazards:
            measure_ids = [get_measure_id(calc, hazard_type) for calc in calcs_by_asset]
            measure_ids_for_hazard[hazard_type] = measure_ids
            for hazard_indicator_id in sorted(
                hazard_type_indicators.get(hazard_type, set())
            ):
                measure_ids_drilldown = [
                    get_measure_id(calc, hazard_type, hazard_indicator_id)
                    for calc in calcs_by_asset
                ]
                measure_ids_for_hazard_drilldown[(hazard_type, hazard_indicator_id)] = (
                    measure_ids_drilldown
                )
        return (
            measure_ids_for_hazard,
            measure_id_lookup,
            measure_ids_for_hazard_drilldown,
        )

    def calculate_risk_measures(
        self,
        assets: Sequence[Asset],
        scenarios: Sequence[str],
        years: Sequence[int],
        financial_data_provider: FinancialDataProvider = EqualDistributionFinancialDataProvider(),
        include_mitigated: bool = False,
    ) -> tuple[
        dict[ImpactKey, list[AssetImpactResult]],
        dict[MeasureKey, Measure],
        PortfolioQuantities,
    ]:
        """Calculate risk measures for a set of assets, scenarios, and years, according to the selected method calculation.

        For the Default Method:
        The impact of the historical scenario is chosen as the base impact, and risk measures are
        calculated using the calc_measure function defined in the RealEstateToyRiskMeasures class. This method performs
        calculations differently depending on whether the hazard is chronic heat or another type. The difference between
        the two methods is that calc_measure_cooling uses mean impacts for calculations, while calc_measure_acute uses
        exceedance curves. In both cases, a Measure object is returned, which contains a score (REDFLAG, HIGH, MEDIUM, LOW),
        measures_0 (future_loss), and a definition.

        Args:
            assets (Sequence[Asset]): List of assets.
            scenarios (Sequence[str]): List of prospective scenarios.
            years (Sequence[int]): List of years for the calculations.
            include_mitigated (bool): If True, also return portfolio-level measures and quantities
                calculated net of mitigation (e.g. insurance claim payments), where supported.

        Return:
            Tuple[
                Dict[ImpactKey, List[AssetImpactResult]],
                Dict[MeasureKey, Measure]
                Dict[RiskQuantityKey, Quantity],
            ]: A tuple containing:
                - Asset-level results for each asset, hazard type, scenario and year.
                - Score-based risk measures for each asset, hazard type, scenario and year; also portfolio-level scores.
                - Portfolio-level quantities.

        """
        impacts = self._calculate_all_impacts(
            assets, scenarios, years, include_histo=True
        )
        measures: dict[MeasureKey, Measure] = {}
        aggregated_measures: dict[MeasureKey, Measure] = {}
        measure_calc_assets: dict[RiskMeasureCalculator, list[Asset]] = defaultdict(
            list
        )
        for asset in assets:
            measure_calc = self._calculator_for_asset(asset)
            if measure_calc is not None:
                measure_calc_assets[measure_calc].append(asset)
        for measure_calc, assets_for_calc in measure_calc_assets.items():
            for asset in assets_for_calc:
                for scenario in scenarios:
                    for year in [None] if scenario == "historical" else years:
                        for hazard_type in measure_calc.supported_hazards():
                            base_impacts = impacts.get(
                                ImpactKey(
                                    asset=asset,
                                    hazard_type=hazard_type,
                                    scenario="historical",
                                    key_year=None,
                                ),
                                [],
                            )
                            # the future impact might also be the historical if that is also specified
                            fut_impacts = impacts.get(
                                ImpactKey(
                                    asset=asset,
                                    hazard_type=hazard_type,
                                    scenario=scenario,
                                    key_year=year,
                                ),
                                [],
                            )
                            # if there are multiple impacts (e.g. from multiple vulnerability models), we
                            # pass to the measure calculator. It will either aggregate, or return
                            # multiple measures with different hazard indicator IDs.
                            risk_measure = measure_calc.calc_measure(
                                hazard_type, base_impacts, fut_impacts
                            )
                            if isinstance(risk_measure, Measure):
                                measures[
                                    MeasureKey(asset, scenario, year, hazard_type)
                                ] = risk_measure
                            else:
                                for (
                                    hazard_indicator_id,
                                    measure,
                                ) in risk_measure.items():
                                    measures[
                                        MeasureKey(
                                            asset,
                                            scenario,
                                            year,
                                            hazard_type,
                                            hazard_indicator_id,
                                        )
                                    ] = measure
            aggregated_measures.update(
                measure_calc.aggregate_risk_measures(measures, assets, scenarios, years)
            )

        # calculate portfolio measures
        portfolio_measures, portfolio_quantities = (
            self._portfolio_measure_calculator.calculate_risk_measures(
                financial_data_provider,
                aggregated_measures,
                impacts,
                include_mitigated=include_mitigated,
            )
        )
        aggregated_measures.update(portfolio_measures)
        return impacts, aggregated_measures, portfolio_quantities

    def _calculator_for_asset(self, asset: Asset) -> RiskMeasureCalculator | None:
        return self._asset_level_measure_calculators.get(
            type(asset), self._asset_level_measure_calculators.get(Asset, None)
        )
