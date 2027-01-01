# standard library
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, assert_type

# dependencies
import numpy as np
import xarray as xr
import xarrayspecs as xs
from numpy.typing import NDArray
from pydantic import BaseModel
from pytest import mark, raises

# type hints
Lat = Literal["lat"]
Lon = Literal["lon"]


class CustomArray(xr.DataArray):
    __slots__ = ()


@dataclass
class Temp0(xs.AsDataArray):
    """DataArray specifications using functions, with a factory."""

    temp: Annotated[
        NDArray[Any],
        xs.use("data"),
        xs.dims("lon", "lat"),
        xs.dtype(np.float64),
        xs.attrs(long_name="Temperature", units="K"),
    ]
    lat: Annotated[
        NDArray[Any],
        xs.use("coord"),
        xs.dims("lat"),
        xs.dtype(np.float64),
        xs.attrs(long_name="Latitude", units="deg"),
    ]
    lon: Annotated[
        NDArray[Any],
        xs.use("coord"),
        xs.dims("lon"),
        xs.dtype(np.float64),
        xs.attrs(long_name="Longitude", units="deg"),
    ]
    date: Annotated[str, xs.use("attr")]
    factory: Annotated[type[CustomArray], xs.use("factory")] = CustomArray


@dataclass
class Temp1(xs.AsDataArray):
    """DataArray specifications using type aliases, with a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    lat: Annotated[
        xs.Coord[Lat, np.float64],
        xs.attrs(long_name="Latitude", units="deg"),
    ]
    lon: Annotated[
        xs.Coord[Lon, np.float64],
        xs.attrs(long_name="Longitude", units="deg"),
    ]
    date: xs.Attr[str]
    factory: xs.Factory[CustomArray] = CustomArray


class Temp2(BaseModel, xs.AsDataArray):
    """DataArray specifications using type aliases and Pydantic, with a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    lat: Annotated[
        xs.Coord[Lat, np.float64],
        xs.attrs(long_name="Latitude", units="deg"),
    ]
    lon: Annotated[
        xs.Coord[Lon, np.float64],
        xs.attrs(long_name="Longitude", units="deg"),
    ]
    date: xs.Attr[str]
    factory: xs.Factory[CustomArray] = CustomArray


@dataclass
class Temp3(xs.AsDataArray):
    """DataArray specifications using type aliases, without a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    lat: Annotated[
        xs.Coord[Lat, np.float64],
        xs.attrs(long_name="Latitude", units="deg"),
    ]
    lon: Annotated[
        xs.Coord[Lon, np.float64],
        xs.attrs(long_name="Longitude", units="deg"),
    ]
    date: xs.Attr[str]


class Temp4(BaseModel, xs.AsDataArray):
    """DataArray specifications using type aliases and Pydantic, without a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    lat: Annotated[
        xs.Coord[Lat, np.float64],
        xs.attrs(long_name="Latitude", units="deg"),
    ]
    lon: Annotated[
        xs.Coord[Lon, np.float64],
        xs.attrs(long_name="Longitude", units="deg"),
    ]
    date: xs.Attr[str]


@dataclass
class TempWithoutCoord(xs.AsDataArray):
    """DataArray specifications without coordinates."""

    temp: Annotated[Any, xs.use("data")]


@dataclass
class TempWithAsis(xs.AsDataArray):
    """DataArray specifications with a coordinate used as is (others are ignored)."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    lat: Annotated[
        Any,
        xs.use("coord"),
        xs.dims("x"),
        xs.dtype(np.float32),
        xs.attrs(a=0),
        xs.encoding(a=0),
        xs.asis(True),
    ]


@dataclass
class TempWithoutAsis(xs.AsDataArray):
    """DataArray specifications with a coordinate not used as is."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    lat: Annotated[Any, xs.use("coord"), xs.dims("lat")]


@dataclass
class TempWithoutDims(xs.AsDataArray):
    """DataArray specifications with a coordinate without dims."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    lat: Annotated[Any, xs.use("coord")]


@dataclass
class TempWithBroadcast(xs.AsDataArray):
    """DataArray specifications with fields to be broadcast."""

    temp: Annotated[
        Any,
        xs.use("data"),
        xs.dims("lon", "lat"),
        xs.dtype(np.float32),
        xs.broadcast(True),
    ]
    area: Annotated[Any, xs.use("coord"), xs.dims("lat", "lon"), xs.broadcast(True)]
    lat: Annotated[Any, xs.use("coord"), xs.dims("lat"), xs.broadcast(True)]
    lon: Annotated[Any, xs.use("coord"), xs.dims("lon"), xs.broadcast(True)]


@dataclass
class TempWithBroadcastOnly(xs.AsDataArray):
    """DataArray specifications with a coordinate to be broadcast to data."""

    temp: Annotated[Any, xs.use("data")]
    area: Annotated[Any, xs.use("coord"), xs.dims("lat"), xs.broadcast(True)]


@dataclass
class TempWithUnusedData(xs.AsDataArray):
    """DataArray specifications with data that is not used but has the same dims."""

    unused: Annotated[Any, xs.use("data"), xs.dims("lat")]
    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    lat: Annotated[Any, xs.use("coord"), xs.dims("lat"), xs.broadcast(True)]


@dataclass
class TempWithEncoding(xs.AsDataArray):
    """DataArray specifications with encoding."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    encoding: xs.Encoding[Any]


@dataclass
class TempWithSameNames(xs.AsDataArray):
    """DataArray specifications with fields that have the same name."""

    temp_0: Annotated[Any, xs.use("data"), xs.name("temp")]
    temp_1: Annotated[Any, xs.use("data")]
    temp_2: Annotated[Any, xs.use("data"), xs.name("temp")]
    encoding_0: Annotated[Any, xs.use("encoding"), xs.name("encoding")]
    encoding_1: Annotated[Any, xs.use("encoding")]
    encoding_2: Annotated[Any, xs.use("encoding"), xs.name("encoding")]


@dataclass
class TempWithSameNamesInMappings(xs.AsDataArray):
    """DataArray specifications with mappings that have the same name."""

    temps_0: Annotated[Any, xs.use("data_vars")]
    temps_1: Annotated[Any, xs.use("data_vars")]


@dataclass
class TempWithUnusedFields(xs.AsDataArray):
    """DataArray specifications with fields without use."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    other_0: Any
    other_1: Annotated[Any, xs.use()]
    other_2: Annotated[Any, xs.use(None)]


def test_asdataarray() -> None:
    np.random.seed(0)
    da_0 = Temp0.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.array([0, 1]),
        np.array([2, 3]),
        "2026-03-01",
    )
    np.random.seed(0)
    da_1 = Temp1.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.array([0, 1]),
        np.array([2, 3]),
        "2026-03-01",
    )
    np.random.seed(0)
    da_2 = Temp2.new(
        temp=np.random.uniform(273, 293, size=(2, 2)),
        lat=np.array([0, 1]),
        lon=np.array([2, 3]),
        date="2026-03-01",
    )
    xr.testing.assert_equal(da_0, da_1)
    xr.testing.assert_equal(da_0, da_2)
    assert_type(da_0, CustomArray)
    assert_type(da_1, CustomArray)
    assert_type(da_2, CustomArray)
    assert type(da_0) is CustomArray
    assert type(da_1) is CustomArray
    assert type(da_2) is CustomArray


def test_asdataarray_without_factory() -> None:
    np.random.seed(0)
    da_3 = Temp3.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.array([0, 1]),
        np.array([2, 3]),
        "2026-03-01",
    )
    np.random.seed(0)
    da_4 = Temp4.new(
        temp=np.random.uniform(273, 293, size=(2, 2)),
        lat=np.array([0, 1]),
        lon=np.array([2, 3]),
        date="2026-03-01",
    )
    xr.testing.assert_equal(da_3, da_4)
    assert_type(da_3, xr.DataArray)
    assert_type(da_4, xr.DataArray)
    assert type(da_3) is xr.DataArray
    assert type(da_4) is xr.DataArray


def test_asdataarray_with_dataarray() -> None:
    temp = xr.DataArray(
        [0.0, 1.0],
        dims="lat",
        coords={"lat": [0, 1]},
        attrs={"units": "K"},
    )
    da = TempWithoutCoord.new(temp)
    xr.testing.assert_identical(da, temp.rename("temp"))


def test_asdataarray_with_dataarray_and_coord() -> None:
    temp = xr.DataArray([0.0, 1.0], dims="lat", coords={"lat": [0, 1], "lon": 2})
    da = TempWithoutAsis.new(temp, np.array([3, 4]))
    xr.testing.assert_identical(
        da, xr.DataArray([0.0, 1.0], {"lat": [3, 4]}, "lat", "temp")
    )


@mark.parametrize(
    "lat",
    [
        xr.DataArray([0, 1], dims="lat", attrs={"units": "deg"}),
        xr.Variable("lat", [0, 1], {"units": "deg"}),
        ("lat", [0, 1]),
        np.array([0, 1]),
        0,
    ],
)
def test_asdataarray_with_asis(lat: Any) -> None:
    temp = np.array([0.0, 1.0])
    da = TempWithAsis.new(temp, lat)
    xr.testing.assert_identical(da, xr.DataArray(temp, {"lat": lat}, "lat", "temp"))


def test_asdataarray_without_asis() -> None:
    with raises(TypeError, match="ambiguous"):
        TempWithoutAsis.new(np.array([0.0, 1.0]), xr.DataArray([0, 1], dims="lat"))


@mark.parametrize("lat", [np.array([0, 1]), 0])
def test_asdataarray_without_dims(lat: Any) -> None:
    with raises(TypeError, match="Could not convert"):
        TempWithoutDims.new(np.array([0.0, 1.0]), lat)


@mark.parametrize("scalar", [1, 1.0, np.float64(1), np.array(1)])
def test_asdataarray_with_broadcast(scalar: Any) -> None:
    lat, lon = np.array([0, 1]), np.array([2, 3, 4])
    temp, area = np.ones((3, 2), np.float32), np.ones((2, 3))
    coords = {"area": (("lat", "lon"), area), "lat": lat, "lon": lon}
    expected = xr.DataArray(temp, coords, ("lon", "lat"), "temp")

    for da in [
        TempWithBroadcast.new(scalar, area, lat, lon),
        TempWithBroadcast.new(temp, scalar, lat, lon),
        TempWithBroadcast.new(scalar, scalar, lat, lon),
        TempWithBroadcast.new(temp, area, lat, lon),
    ]:
        xr.testing.assert_equal(da, expected)
        assert da.dtype == np.float32
        assert list(da.coords) == ["area", "lat", "lon"]


def test_asdataarray_with_broadcast_and_unknown_size() -> None:
    with raises(ValueError):
        TempWithBroadcast.new(np.array(0), 0, np.array([0, 1]), 0)


def test_asdataarray_with_broadcast_and_dataarray() -> None:
    temp = xr.DataArray([0.0, 1.0], dims="lat", name="temp")
    da = TempWithBroadcastOnly.new(temp, 1)
    xr.testing.assert_identical(da, temp.assign_coords(area=("lat", [1, 1])))


def test_asdataarray_with_broadcast_and_unused_data() -> None:
    da = TempWithUnusedData.new(np.zeros(3), np.zeros(2), 1)
    xr.testing.assert_identical(
        da, xr.DataArray([0.0, 0.0], {"lat": [1, 1]}, "lat", "temp")
    )


def test_asdataarray_with_encoding() -> None:
    temp = np.array([0.0, 1.0])
    assert TempWithEncoding.new(temp, {"a": 0}).encoding == {"a": 0}
    assert TempWithEncoding.new(temp, None).encoding == {}


def test_asdataarray_with_same_names() -> None:
    da = TempWithSameNames.new(0, 1, 2, {"a": 0}, {"a": 1}, {"a": 2})
    xr.testing.assert_identical(da, xr.DataArray(2, name="temp"))
    assert da.encoding == {"a": 2}


def test_asdataarray_with_same_names_in_mappings() -> None:
    da = TempWithSameNamesInMappings.new({"a": 0, "b": 1}, {"a": 2})
    xr.testing.assert_identical(da, xr.DataArray(2, name="a"))


@mark.parametrize("other", [None, 0, "a", {"a": 0}])
def test_asdataarray_with_unused_fields(other: Any) -> None:
    temp = np.array([0.0, 1.0])
    expected = xr.DataArray(temp, dims="lat", name="temp")
    da = TempWithUnusedFields.new(temp, other, other, other)
    xr.testing.assert_identical(da, expected)


# calls that type checkers must reject (unused ignore comments are reported)
if TYPE_CHECKING:
    x: Any = None

    # missing arguments
    Temp0.new()  # type: ignore
    Temp1.new()  # type: ignore
    Temp2.new()  # type: ignore
    Temp3.new()  # type: ignore
    Temp4.new()  # type: ignore

    # wrong type of argument
    Temp0.new(x, x, x, 0)  # type: ignore
    Temp1.new(x, x, x, 0)  # type: ignore
    Temp2.new(temp=x, lat=x, lon=x, date=0)  # type: ignore
    Temp3.new(x, x, x, 0)  # type: ignore
    Temp4.new(temp=x, lat=x, lon=x, date=0)  # type: ignore

    # unexpected argument (Pydantic ignores it by default)
    Temp0.new(x, x, x, "a", unknown=0)  # type: ignore
    Temp1.new(x, x, x, "a", unknown=0)  # type: ignore
    Temp3.new(x, x, x, "a", unknown=0)  # type: ignore
