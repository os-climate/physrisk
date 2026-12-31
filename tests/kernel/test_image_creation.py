import io
import os
import warnings

import numpy as np
import pytest
import zarr
import zarr.storage
from dependency_injector import providers
from PIL import Image

from physrisk.api.v1.hazard_data import HazardResource, MapInfo, ScenarioYears
from physrisk.container import Container
from physrisk.data import colormap_provider
from physrisk.data.image_creator import (
    ImageCreator,
    image_from_packed_rgba,
    index_display_name_and_units,
    to_rgba,
)
from physrisk.data.inventory import Inventory
from physrisk.data.pregenerated_hazard_model import ZarrHazardModel
from physrisk.data.scenario_year_resolution import (
    InterpolatedYearResolver,
    resolve_exact_year,
)
from physrisk.data.zarr_reader import ZarrReader
from physrisk.hazard_models.core_hazards import (
    InventoryHazardResourceSelector,
)
from physrisk.kernel.hazard_model import HazardModelFactory, Tile
from physrisk.kernel.hazards import HazardKind
from tests.data.test_hazard_model_store import create_test_array


@pytest.mark.parametrize(
    "dim_name, units, kind, indicator_id, expected",
    [
        # generic 'index' dimension: name inferred from hazard kind
        (
            "index",
            "default",
            HazardKind.ACUTE,
            "flood_depth",
            ("return period", "years"),
        ),
        (
            "index",
            "default",
            HazardKind.CHRONIC,
            "days_wbgt_above",
            ("threshold", "°C"),
        ),
        ("index", "", HazardKind.CHRONIC, "water_demand", ("threshold", "")),
        # named dimensions displayed as named
        ("min_max", "", HazardKind.ACUTE, "flood_sop", ("min/max", "")),
        (
            "return_period",
            "",
            HazardKind.ACUTE,
            "max_speed",
            ("return period", "years"),
        ),
        (
            "return_period",
            "years",
            HazardKind.ACUTE,
            "flood_depth",
            ("return period", "years"),
        ),
        (
            "threshold",
            "",
            HazardKind.CHRONIC,
            "months/spei12m/below/index",
            ("threshold", ""),
        ),
    ],
)
def test_index_display_name_and_units(dim_name, units, kind, indicator_id, expected):
    assert index_display_name_and_units(dim_name, units, kind, indicator_id) == expected


def test_to_rgba():
    im = np.array([[1.2, 0.8], [0.5, 0.4]])
    colormap = colormap_provider.colormap("test")

    def get_colors(index: int):
        return colormap[str(index)]

    result = to_rgba(im, get_colors)
    # Max should be 255, min should be 1. Other values span the 253 elements from 2 to 254.
    expected = np.array(
        [
            [255, 2 + (0.8 - 0.4) * 253 / (1.2 - 0.4)],
            [2 + (0.5 - 0.4) * 253 / (1.2 - 0.4), 1],
        ]
    )
    np.testing.assert_equal(result, expected.astype(np.uint8))


def index_colors(index: int):
    return [index, 0, 0, 0]


@pytest.mark.parametrize(
    ("values", "kwargs", "expected"),
    [
        ([-1.0, 0.0, 1.0], {"nodata_lower": 0.0}, [0, 0, 1]),
        ([-1.0, 0.0, 1.0], {"nodata_upper": 0.0}, [1, 0, 0]),
        ([-9999.0, 0.0, 10.0], {"nodata_lower": -999.0}, [0, 1, 255]),
    ],
)
def test_to_rgba_excludes_nodata_from_scaling(values, kwargs, expected):
    result = to_rgba(np.array([values]), index_colors, **kwargs)

    np.testing.assert_array_equal(result, [expected])


def test_to_rgba_handles_constant_arrays_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = to_rgba(np.array([[5.0, 5.0]]), index_colors)

    np.testing.assert_array_equal(result, [[1, 1]])


def test_to_rgba_handles_all_nodata():
    result = to_rgba(np.array([[np.nan, -1.0]]), index_colors, nodata_lower=0.0)

    np.testing.assert_array_equal(result, [[0, 0]])


def test_to_image_rejects_unsupported_dimensions(mock_inventory):
    store = zarr.storage.MemoryStore()
    root = zarr.open_group(store=store, mode="w", zarr_format=2)
    create_test_array(root, "map", shape=(2, 2), dtype="f4")
    creator = ImageCreator(
        mock_inventory, ZarrReader(store), InterpolatedYearResolver()
    )

    with pytest.raises(ValueError):
        creator._to_image({"map": 1.0})


def test_image_creation_log_scaling():
    colormap = colormap_provider.colormap("test")

    def get_colors(index: int):
        return colormap[str(index)]

    im = np.array([[0.3, 0.1], [0.01, 0.005]])
    result = to_rgba(
        im.copy(), get_colors, min_value=0.01, max_value=0.3, scaling="log"
    )
    # 0.3 >= max -> 255; 0.01 and 0.005 <= min -> 1;
    # 0.1 -> 2 + 253 * log(0.1 / 0.01) / log(0.3 / 0.01)
    expected = np.array(
        [
            [255, 2 + 253 * np.log(0.1 / 0.01) / np.log(0.3 / 0.01)],
            [1, 1],
        ]
    )
    np.testing.assert_equal(result, expected.astype(np.uint8))


def test_log_scaling_requires_positive_min():
    colormap = colormap_provider.colormap("test")

    def get_colors(index: int):
        return colormap[str(index)]

    im = np.array([[0.3, 0.1], [0.01, 0.005]])
    with pytest.raises(ValueError):
        to_rgba(im.copy(), get_colors, min_value=0.0, max_value=0.3, scaling="log")


def _make_inventory(group_id: str = "public"):
    return Inventory(
        hazard_resources=[
            HazardResource(
                path="test_array_{scenario}_{year}",
                group_id=group_id,
                hazard_type="",
                indicator_id="",
                indicator_model_gcm="",
                display_name="",
                description="",
                scenarios=[ScenarioYears(id="ssp585", years=[2030, 2050])],
                units="",
                map=MapInfo(
                    path="test_array_{scenario}_{year}",
                    bounds=[],
                    colormap=None,
                    source="",
                ),
            )
        ]
    )


@pytest.fixture
def mock_inventory():
    return _make_inventory()


@pytest.fixture
def zarr_store():
    store = zarr.storage.MemoryStore()
    root = zarr.open_group(store=store, mode="w", zarr_format=2)

    im = np.array([[1.2, 0.8], [0.5, 0.4]])
    im2 = np.array([[1.2 + 1.0, 0.8 + 1.0], [0.5 + 1.0, 0.4 + 1.0]])

    z = create_test_array(
        root,
        "test_array_ssp585_2030/1",
        shape=(1, im.shape[0], im.shape[1]),
        chunks=(1, im.shape[0], im.shape[1]),
        dtype="f4",
    )
    z[0, :, :] = im

    z2 = create_test_array(
        root,
        "test_array_ssp585_2050/1",
        shape=(1, im2.shape[0], im2.shape[1]),
        chunks=(1, im2.shape[0], im2.shape[1]),
        dtype="f4",
    )
    z2[0, :, :] = im2

    return store


def test_interpolation(mock_inventory, zarr_store):
    converter = ImageCreator(
        inventory=mock_inventory,
        scenario_year_resolver=InterpolatedYearResolver(),
        reader=ZarrReader(zarr_store),
    )

    result = converter.create_image(
        "test_array_{scenario}_{year}",
        "ssp585",
        2040,
        min_value=0,
        max_value=2,
        tile=Tile(0, 0, 0),
    )

    rgba = np.array(
        [[3359327438, 3361634792], [3363478004, 3364201462]], dtype=np.uint32
    )
    image_bytes = io.BytesIO()
    image_from_packed_rgba(rgba).save(image_bytes, format="PNG")
    expected = image_bytes.getvalue()

    np.testing.assert_equal(result, expected)


def test_difference_image(mock_inventory, zarr_store):
    converter = ImageCreator(
        inventory=mock_inventory,
        scenario_year_resolver=InterpolatedYearResolver(),
        reader=ZarrReader(zarr_store),
    )

    def colormap_indices(image_bytes: bytes) -> np.ndarray:
        # for the 'test' colormap, the red component is the colormap index
        return np.array(Image.open(io.BytesIO(image_bytes)))[:, :, 0]

    def difference_indices(compare_year: int) -> np.ndarray:
        return colormap_indices(
            converter.create_image(
                "test_array_{scenario}_{year}",
                "ssp585",
                2050,
                colormap="test",
                min_value=-2,
                max_value=2,
                tile=Tile(0, 0, 0),
                compare_scenario="ssp585",
                compare_year=compare_year,
            )
        )

    # 2050 array is the 2030 array + 1.0
    colormap = colormap_provider.colormap("test")
    expected = to_rgba(
        np.full((2, 2), 1.0),
        lambda index: colormap[str(index)],
        min_value=-2,
        max_value=2,
    ).view(np.uint8)[:, ::4]
    np.testing.assert_equal(difference_indices(2030), expected)
    # no change is shown as nodata
    np.testing.assert_equal(difference_indices(2050), np.zeros((2, 2)))

    with pytest.raises(ValueError):
        converter.create_image(
            "test_array_{scenario}_{year}", "ssp585", 2050, compare_year=2030
        )


def test_image_info_includes_tile_size(mock_inventory, zarr_store, monkeypatch):
    resource = next(iter(mock_inventory.resources.values())).model_copy(
        update={"hazard_type": "Fire"}
    )
    reader = ZarrReader(zarr_store)
    monkeypatch.setattr(
        reader, "ls", lambda path: [path + "1", path + "3", path + "metadata"]
    )
    creator = ImageCreator(Inventory([resource]), reader, InterpolatedYearResolver())

    assert creator.get_info(resource.key(), "ssp585", 2040) == (
        [0],
        [0],
        "return period",
        "years",
        3,
        512,
    )


@pytest.mark.parametrize(
    "map_index_values, expected_available",
    [
        # if map index values are not specified, only the highest is generated
        (None, [1000]),
        ([100, 1000], [100, 1000]),
        # values not in the array are not available
        ([50, 100], [100]),
    ],
)
def test_image_info_available_index_values(map_index_values, expected_available):
    store = zarr.storage.MemoryStore()
    root = zarr.open_group(store=store, mode="w", zarr_format=2)
    z = create_test_array(root, "test_array_ssp585_2030/1", shape=(3, 2, 2), dtype="f4")
    z.attrs["index_values"] = [10, 100, 1000]
    resource = HazardResource(
        path="test_array_{scenario}_{year}",
        hazard_type="RiverineInundation",
        indicator_id="flood_depth",
        indicator_model_gcm="",
        display_name="",
        description="",
        scenarios=[ScenarioYears(id="ssp585", years=[2030])],
        units="m",
        map=MapInfo(
            path="test_array_{scenario}_{year}",
            bounds=[],
            colormap=None,
            index_values=map_index_values,
            source="map_array_pyramid",
        ),
    )
    creator = ImageCreator(
        Inventory([resource]), ZarrReader(store), InterpolatedYearResolver()
    )

    all_index_values, available, *_ = creator.get_info(resource.key(), "ssp585", 2030)
    assert all_index_values == [10, 100, 1000]
    assert available == expected_available


_TEST_REQUEST_DICT = {
    "resource": "test_array_{scenario}_{year}",
    "scenario_id": "ssp585",
    "year": 2040,
    "min_value": 0.0,
    "max_value": 2.0,
    "tile": Tile(0, 0, 0),
    "index": 0,
}


def _expected_test_image_bytes():
    rgba = np.array(
        [[3359327438, 3361634792], [3363478004, 3364201462]], dtype=np.uint32
    )
    image_bytes = io.BytesIO()
    image_from_packed_rgba(rgba).save(image_bytes, format="PNG")
    return image_bytes.getvalue()


def _build_requester(inventory, zarr_store, enforce_permissions: bool = True):
    resource_selector = InventoryHazardResourceSelector(inventory)

    class TestHazardModelFactory(HazardModelFactory):
        def hazard_model(
            self,
            interpolation: str | None = "floor",
            provider_max_requests: dict[str, int] | None = None,
            interpolate_years: bool = False,
        ):
            if provider_max_requests is None:
                provider_max_requests = {}
            return ZarrHazardModel(
                scenario_year_resolver=resolve_exact_year,
                resource_selector=resource_selector,
                store=zarr_store,
            )

        def image_creator(self):
            return ImageCreator(
                inventory, ZarrReader(store=zarr_store), InterpolatedYearResolver()
            )

    container = Container()
    container.override_providers(
        hazard_model_factory=providers.Factory(TestHazardModelFactory)
    )
    container.override_providers(inventory=providers.Singleton(lambda: inventory))
    container.override_providers(zarr_reader=ZarrReader(store=zarr_store))
    container.config.enforce_permissions.from_value(enforce_permissions)
    return container.requester()


def test_request(mock_inventory, zarr_store):
    res = _build_requester(mock_inventory, zarr_store).get_image(_TEST_REQUEST_DICT)
    np.testing.assert_equal(res, _expected_test_image_bytes())


def test_request_permission_enforcement(zarr_store):
    """get_image should reject a restricted-group resource by default, but
    allow it when the container's enforce_permissions config is disabled."""
    restricted_inventory = _make_inventory(group_id="restricted")

    with pytest.raises(PermissionError):
        _build_requester(restricted_inventory, zarr_store).get_image(_TEST_REQUEST_DICT)

    res = _build_requester(
        restricted_inventory, zarr_store, enforce_permissions=False
    ).get_image(_TEST_REQUEST_DICT)
    np.testing.assert_equal(res, _expected_test_image_bytes())


@pytest.mark.skip(reason="just example")
def test_write_file(mock_inventory):
    # show how to create image from zarr array
    # useful for testing image generation
    test_output_dir = "{set me}"
    test_path = "wildfire/jupiter/v1/wildfire_probability_ssp585_2050_map"
    store = zarr.storage.LocalStore(
        os.path.join(test_output_dir, "hazard_test", "hazard.zarr")
    )
    creator = ImageCreator(
        mock_inventory, ZarrReader(store), InterpolatedYearResolver()
    )
    creator.to_file(os.path.join(test_output_dir, "test.png"), test_path)


def test_image_combines_weights_for_same_historical_proxy(mock_inventory, zarr_store):
    creator = ImageCreator(
        mock_inventory, ZarrReader(zarr_store), InterpolatedYearResolver()
    )
    resource_id = "test_array_{scenario}_{year}"
    # There is no historical map: both interpolation inputs use the 2030 map.
    # Fixed color limits make any lost weight visible in the resulting pixels.
    image_2027 = creator.create_image(
        resource_id, "ssp585", 2027, tile=Tile(0, 0, 0), min_value=0, max_value=2
    )
    image_2030 = creator.create_image(
        resource_id, "ssp585", 2030, tile=Tile(0, 0, 0), min_value=0, max_value=2
    )
    assert image_2027 == image_2030
