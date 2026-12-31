import json

import numpy as np
import pytest
from pydantic import ValidationError

from physrisk import requests
from physrisk.api.v1.hazard_data import HazardDataRequestItem
from physrisk.container import Container
from physrisk.data.hazard_data_provider import HazardDataHint
from physrisk.data.inventory import EmbeddedInventory
from physrisk.data.pregenerated_hazard_model import ZarrHazardModel
from physrisk.data.scenario_year_resolution import resolve_exact_year
from physrisk.data.zarr_reader import ZarrReader
from physrisk.hazard_models.core_hazards import get_default_hazard_resource_selector
from physrisk.kernel.hazards import ChronicHeat, RiverineInundation
from physrisk.utils import encoder

from ..data.test_hazard_model_store import (
    TestData,
    ZarrStoreMocker,
    get_hazard_path,
    get_mock_hazard_model_store_single_curve,
    mock_hazard_model_store_heat,
)
from .test_container import TestContainer


def test_hazard_data_availability():
    # test that validation passes:
    container = Container()
    container.override(TestContainer())
    requester = container.requester()
    _ = requester.get(request_id="get_hazard_data_availability", request_dict={})


def test_hazard_data_request_item_rejects_unknown_hazard_type():
    with pytest.raises(ValidationError, match="NotAHazard"):
        HazardDataRequestItem(
            request_item_id="test_unknown",
            hazard_type="NotAHazard",
            longitudes=[20.3162],
            latitudes=[45.4089],
            year=2035,
            scenario="ssp585",
            indicator_id="hazard_indicator",
        )


@pytest.mark.live_data("dev")
def test_hazard_data_description(clear_credentials):
    # test that validation passes:
    container = Container()
    requester = container.requester()
    _ = requester.get(
        request_id="get_hazard_data_description",
        request_dict={"paths": ["test_path.md"]},
    )


@pytest.mark.live_data("dev")
def test_available_sources(clear_credentials):
    # test that validation passes:
    container = Container()
    requester = container.requester()
    resp = requester.get(request_id="get_available_sources", request_dict={})
    # Uncomment the following lines to save the response to a file for debugging
    # with open("available_sources.json", "w") as f:
    #     f.write(resp)
    assert resp != "[]"


def test_default_resource_selector_paths():
    inventory = EmbeddedInventory()
    resource_selector = get_default_hazard_resource_selector(inventory)
    result_heat = get_hazard_path(
        resource_selector,
        ChronicHeat,
        indicator_id="mean_degree_days/above/32c",
        scenario="ssp585",
        year=2050,
    )
    result_flood = get_hazard_path(
        resource_selector,
        RiverineInundation,
        indicator_id="flood_depth",
        scenario="ssp585",
        year=2050,
    )
    result_flood_hist = get_hazard_path(
        resource_selector,
        RiverineInundation,
        indicator_id="flood_depth",
        scenario="historical",
        year=2080,
    )
    result_heat_hint = get_hazard_path(
        resource_selector,
        ChronicHeat,
        indicator_id="mean_degree_days/above/32c",
        scenario="ssp585",
        year=2050,
        hint=HazardDataHint(
            path="chronic_heat/osc/v2/mean_degree_days_v2_above_32c_CMCC-ESM2_{scenario}_{year}"
        ),
    )

    assert (
        result_heat
        == "chronic_heat/osc/v2/mean_degree_days_v2_above_32c_ACCESS-CM2_ssp585_2050"
    )
    assert result_flood == "inundation/wri/v2/inunriver_rcp8p5_MIROC-ESM-CHEM_2050"
    assert result_flood_hist == "inundation/wri/v2/inunriver_rcp4p5_MIROC-ESM-CHEM_2030"
    assert (
        result_heat_hint
        == "chronic_heat/osc/v2/mean_degree_days_v2_above_32c_CMCC-ESM2_ssp585_2050"
    )


def test_zarr_reading():
    request_dict = {
        "items": [
            {
                "request_item_id": "test_inundation",
                "event_type": "RiverineInundation",
                "longitudes": TestData.longitudes[0:3],  # coords['longitudes'][0:100],
                "latitudes": TestData.latitudes[0:3],  # coords['latitudes'][0:100],
                "year": 2080,
                "scenario": "rcp8p5",
                "indicator_id": "flood_depth",
                "indicator_model_gcm": "MIROC-ESM-CHEM",
            }
        ],
    }
    # validate request
    request = requests.HazardDataRequest(**request_dict)  # type: ignore

    store = get_mock_hazard_model_store_single_curve()

    result = requests._get_hazard_data(
        request,
        ZarrHazardModel(
            scenario_year_resolver=resolve_exact_year,
            resource_selector=get_default_hazard_resource_selector(EmbeddedInventory()),
            reader=ZarrReader(store=store),
        ),
    )

    np.testing.assert_array_almost_equal_nulp(
        result.items[0].intensity_curve_set[0].intensities, np.zeros(9)
    )
    np.testing.assert_array_almost_equal_nulp(
        result.items[0].intensity_curve_set[1].intensities,
        np.linspace(0.1, 1.0, 9, dtype="f4"),
    )
    np.testing.assert_array_almost_equal_nulp(
        result.items[0].intensity_curve_set[2].intensities, np.zeros(9)
    )


def test_zarr_reading_chronic():
    request_dict = {
        "group_ids": ["osc"],
        "items": [
            {
                "request_item_id": "test_inundation",
                "event_type": "ChronicHeat",
                "longitudes": TestData.longitudes[0:3],  # coords['longitudes'][0:100],
                "latitudes": TestData.latitudes[0:3],  # coords['latitudes'][0:100],
                "year": 2050,
                "scenario": "ssp585",
                "indicator_id": "mean_degree_days/above/32c",
            }
        ],
    }
    # validate request
    request = requests.HazardDataRequest(**request_dict)  # type: ignore

    store = mock_hazard_model_store_heat(TestData.longitudes, TestData.latitudes)

    resource_selector = get_default_hazard_resource_selector(EmbeddedInventory())
    result = requests._get_hazard_data(
        request,
        ZarrHazardModel(
            scenario_year_resolver=resolve_exact_year,
            resource_selector=resource_selector,
            reader=ZarrReader(store),
        ),
    )
    np.testing.assert_array_almost_equal_nulp(
        result.items[0].intensity_curve_set[0].intensities[0], 600.0
    )


def test_zarr_reading_string_index_values():
    """Index values may be labels rather than numbers (e.g. FLOPROS standard of
    protection has 'min' and 'max'); rounding to significant figures must not fail."""
    path = "inundation/flopros_riverine/v1/flood_sop/sop"
    mocker = ZarrStoreMocker()
    mocker.add_curves_global(
        path,
        TestData.longitudes[0:3],
        TestData.latitudes[0:3],
        ["min", "max"],
        [100.0, 200.0],
        units="years",
    )
    request_dict = {
        "items": [
            {
                "request_item_id": "test_sop",
                "event_type": "RiverineInundation",
                "longitudes": TestData.longitudes[0:3],
                "latitudes": TestData.latitudes[0:3],
                "year": 1985,
                "scenario": "historical",
                "indicator_id": "flood_sop",
                "path": path,
            }
        ],
    }
    request = requests.HazardDataRequest(**request_dict)  # type: ignore

    result = requests._get_hazard_data(
        request,
        ZarrHazardModel(
            scenario_year_resolver=resolve_exact_year,
            resource_selector=get_default_hazard_resource_selector(EmbeddedInventory()),
            reader=ZarrReader(store=mocker.store),
        ),
        sig_figures=lambda x: encoder.sig_figures(x, 4),
    )

    curve = result.items[0].intensity_curve_set[0]
    assert curve.index_values == ["min", "max"]
    np.testing.assert_allclose(curve.intensities, [100.0, 200.0])


@pytest.mark.live_data("dev")
def test_zarr_reading_live(clear_credentials):
    # needs valid OSC_S3_BUCKET, OSC_S3_ACCESS_KEY, OSC_S3_SECRET_KEY
    container = Container()
    requester = container.requester()

    import json
    from zipfile import ZipFile

    with (
        ZipFile("./tests/api/test_lat_lons.json.zip") as z,
        z.open("test_lat_lons.json") as f,
    ):
        data = json.loads(f.read())

    request1 = {
        "items": [
            {
                "request_item_id": "test_inundation",
                "event_type": "ChronicHeat",
                "longitudes": data["longitudes"],
                "latitudes": data["latitudes"],
                "year": 2030,
                "scenario": "ssp585",
                "indicator_id": "mean_work_loss/high",
            }
        ],
    }

    response_floor = requester.get(request_id="get_hazard_data", request_dict=request1)
    request1["interpolation"] = "linear"  # type: ignore
    response_linear = requester.get(request_id="get_hazard_data", request_dict=request1)
    print(response_linear)

    floor = json.loads(response_floor)["items"][0]["intensity_curve_set"][5][
        "intensities"
    ]
    linear = json.loads(response_linear)["items"][0]["intensity_curve_set"][5][
        "intensities"
    ]

    print(floor)
    print(linear)

    request2 = {
        "items": [
            {
                "request_item_id": "test_inundation",
                "event_type": "CoastalInundation",
                "longitudes": TestData.coastal_longitudes,
                "latitudes": TestData.coastal_latitudes,
                "year": 2080,
                "scenario": "rcp8p5",
                "indicator_id": "flood_depth",
                "model_id": "wtsub/95",
            }
        ],
    }
    response = requester.get(request_id="get_hazard_data", request_dict=request2)
    print(response)


def test_static_information():
    container = Container()
    container.override_providers(inventory_reader=None)
    container.override_providers(zarr_reader=None)
    requester = container.requester()
    static_info = requester.get(request_id="get_static_information", request_dict=None)
    assert json.loads(static_info)["scenario_descriptions"]["ssp585"].startswith(
        "The SSP585 scenario"
    )


def test_hazard_data_request_item_rejects_mismatched_coordinates():
    with pytest.raises(ValidationError, match="must have the same length"):
        HazardDataRequestItem(
            longitudes=[1.0, 2.0, 3.0],
            latitudes=[1.0],
            request_item_id="mismatched",
            indicator_id="flood_depth",
            scenario="historical",
            year=-1,
        )
