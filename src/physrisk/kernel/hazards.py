from enum import Enum
from typing import ClassVar


class IndicatorData(Enum):
    # The hazard data comprises return periods and corresponding hazard indicator values.
    # e.g. for return periods 200, 500, 1000 years, the corresponding flood depth.
    EVENT = 1
    # The hazard data comprises a set of parameter definitions and corresponding parameters.
    # A common case is that the parameters are hazard indicator values at specific thresholds, given by
    # the parameter definitions.
    PARAMETERS = 2


class HazardKind(Enum):
    ACUTE = 1
    CHRONIC = 2
    UNKNOWN = 3


class Hazard:
    kind = HazardKind.UNKNOWN
    indicator_data: ClassVar[dict[str, IndicatorData]] = {}


def hazard_kind(hazard_type: type[Hazard]):
    return hazard_type.kind


def indicator_data(hazard_type: type[Hazard], indicator_id: str):
    default = (
        IndicatorData.EVENT
        if hazard_type.kind == HazardKind.ACUTE
        else IndicatorData.PARAMETERS
    )
    return hazard_type.indicator_data.get(indicator_id, default)


class ChronicHeat(Hazard):
    kind = HazardKind.CHRONIC


class Inundation(Hazard):
    kind = HazardKind.ACUTE
    indicator_data: ClassVar[dict[str, IndicatorData]] = {
        "flood_depth": IndicatorData.EVENT,
        "flood_sop": IndicatorData.PARAMETERS,
    }


class AirTemperature(ChronicHeat):
    pass


class CoastalInundation(Inundation):
    pass


class ChronicWind(Hazard):
    kind = HazardKind.CHRONIC


class CombinedInundation(Hazard):
    kind = HazardKind.CHRONIC


class Drought(Hazard):
    kind = HazardKind.CHRONIC


class Fire(Hazard):
    kind = HazardKind.ACUTE
    indicator_data: ClassVar[dict[str, IndicatorData]] = {
        "fire_probability": IndicatorData.PARAMETERS,
    }


class Hail(Hazard):
    kind = HazardKind.ACUTE
    indicator_data: ClassVar[dict[str, IndicatorData]] = {
        "days/above/5cm": IndicatorData.PARAMETERS,
    }


class PluvialInundation(Inundation):
    pass


class Precipitation(Hazard):
    kind = HazardKind.CHRONIC


class RiverineInundation(Inundation):
    pass


class WaterRisk(Hazard):
    kind = HazardKind.CHRONIC


class WaterTemperature(ChronicHeat):
    pass


class Wind(Hazard):
    kind = HazardKind.ACUTE


class Subsidence(Hazard):
    kind = HazardKind.ACUTE
    indicator_data: ClassVar[dict[str, IndicatorData]] = {
        "subsidence_probability": IndicatorData.PARAMETERS,
    }


def all_hazards() -> list[type[Hazard]]:
    return [
        obj
        for _, obj in sorted(globals().items())
        if isinstance(obj, type) and issubclass(obj, Hazard) and obj is not Hazard
    ]


def hazard_class(name: str) -> type[Hazard]:
    """Return the hazard class with the supplied name.

    Args:
        name: Name of a class defined in this module.

    Returns:
        The matching ``Hazard`` class or subclass.

    Raises:
        AttributeError: The name does not identify a ``Hazard`` class.
    """
    candidate = globals().get(name)
    if not isinstance(candidate, type) or not issubclass(candidate, Hazard):
        raise AttributeError(f"unknown hazard class {name!r}")  # noqa: TRY004
    return candidate


class Landslide(Hazard):
    kind = HazardKind.ACUTE
    indicator_data: ClassVar[dict[str, IndicatorData]] = {
        "landslide_probability": IndicatorData.PARAMETERS,
    }


class Earthquake(Hazard):
    kind = HazardKind.ACUTE
