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


class CustomSet(xr.Dataset):
    __slots__ = ()


@dataclass
class Weather0(xs.AsDataset):
    """Dataset specifications using functions, with a factory."""

    temp: Annotated[
        NDArray[Any],
        xs.use("data"),
        xs.dims("lon", "lat"),
        xs.dtype(np.float64),
        xs.attrs(long_name="Temperature", units="K"),
    ]
    humid: Annotated[
        NDArray[Any],
        xs.use("data"),
        xs.dims("lon", "lat"),
        xs.dtype(np.float64),
        xs.attrs(long_name="Humidity", units="%"),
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
    factory: Annotated[type[CustomSet], xs.use("factory")] = CustomSet


@dataclass
class Weather1(xs.AsDataset):
    """Dataset specifications using type aliases, with a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    humid: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Humidity", units="%"),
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
    factory: xs.Factory[CustomSet] = CustomSet


class Weather2(BaseModel, xs.AsDataset):
    """Dataset specifications using type aliases and Pydantic, with a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    humid: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Humidity", units="%"),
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
    factory: xs.Factory[CustomSet] = CustomSet


@dataclass
class Weather3(xs.AsDataset):
    """Dataset specifications using type aliases, without a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    humid: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Humidity", units="%"),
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


class Weather4(BaseModel, xs.AsDataset):
    """Dataset specifications using type aliases and Pydantic, without a factory."""

    temp: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Temperature", units="K"),
    ]
    humid: Annotated[
        xs.Data[tuple[Lon, Lat], np.float64],
        xs.attrs(long_name="Humidity", units="%"),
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
class WeatherWithAsis(xs.AsDataset):
    """Dataset specifications with fields used as is (others are ignored)."""

    temp: Annotated[
        Any,
        xs.use("data"),
        xs.dims("x"),
        xs.dtype(np.float32),
        xs.attrs(a=0),
        xs.encoding(a=0),
        xs.asis(True),
    ]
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
class WeatherWithoutAsis(xs.AsDataset):
    """Dataset specifications with fields not used as is."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    lat: Annotated[Any, xs.use("coord"), xs.dims("lat")]


@dataclass
class WeatherWithoutDims(xs.AsDataset):
    """Dataset specifications with a data variable without dims."""

    temp: Annotated[Any, xs.use("data")]


@dataclass
class WeatherWithBroadcast(xs.AsDataset):
    """Dataset specifications with fields to be broadcast."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lon", "lat"), xs.broadcast(True)]
    humid: Annotated[Any, xs.use("data"), xs.dims("lon", "lat"), xs.broadcast(True)]
    area: Annotated[Any, xs.use("coord"), xs.dims("lat", "lon"), xs.broadcast(True)]
    lat: Annotated[Any, xs.use("coord"), xs.dims("lat")]


@dataclass
class WeatherWithBroadcastAndAsis(xs.AsDataset):
    """Dataset specifications with fields to be broadcast and those used as is."""

    temp: Annotated[Any, xs.use("data"), xs.asis(True)]
    area: Annotated[Any, xs.use("coord"), xs.dims("lat"), xs.broadcast(True)]
    date: Annotated[
        Any,
        xs.use("coord"),
        xs.dims("lat"),
        xs.broadcast(True),
        xs.asis(True),
    ]
    lat: Annotated[Any, xs.use("coord"), xs.dims("lat")]


@dataclass
class WeatherWithBroadcastAndAsisOnly(xs.AsDataset):
    """Dataset specifications with a field whose size is only in that used as is."""

    temp: Annotated[Any, xs.use("data"), xs.asis(True)]
    area: Annotated[Any, xs.use("coord"), xs.dims("lat"), xs.broadcast(True)]


@dataclass
class WeatherWithBroadcastAndAsisData(xs.AsDataset):
    """Dataset specifications with a field to be broadcast to those used as is."""

    temp: Annotated[Any, xs.use("data"), xs.asis(True)]
    humid: Annotated[Any, xs.use("data"), xs.asis(True)]
    wind: Annotated[Any, xs.use("data"), xs.dims("lon", "lat"), xs.broadcast(True)]


@dataclass
class WeatherWithBroadcastAndAsisCoord(xs.AsDataset):
    """Dataset specifications with a field to be broadcast to a coordinate as is."""

    temp: Annotated[Any, xs.use("data"), xs.asis(True)]
    wind: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.broadcast(True)]
    lat: Annotated[Any, xs.use("coord"), xs.asis(True)]


@dataclass
class WeatherWithObject(xs.AsDataset):
    """Dataset specifications with a data variable of objects."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.dtype(object)]


@dataclass
class WeatherWithEncoding(xs.AsDataset):
    """Dataset specifications with encoding."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    encoding: xs.Encoding[Any]


@dataclass
class WeatherWithUnusedFields(xs.AsDataset):
    """Dataset specifications with fields without use."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    other_0: Any
    other_1: Annotated[Any, xs.use()]
    other_2: Annotated[Any, xs.use(None)]


def test_asdataset() -> None:
    np.random.seed(0)
    ds_0 = Weather0.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.array([0, 1]),
        np.array([2, 3]),
        "2026-03-01",
    )
    np.random.seed(0)
    ds_1 = Weather1.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.array([0, 1]),
        np.array([2, 3]),
        "2026-03-01",
    )
    np.random.seed(0)
    ds_2 = Weather2.new(
        temp=np.random.uniform(273, 293, size=(2, 2)),
        humid=np.random.uniform(0, 100, size=(2, 2)),
        lat=np.array([0, 1]),
        lon=np.array([2, 3]),
        date="2026-03-01",
    )
    xr.testing.assert_equal(ds_0, ds_1)
    xr.testing.assert_equal(ds_0, ds_2)
    assert_type(ds_0, CustomSet)
    assert_type(ds_1, CustomSet)
    assert_type(ds_2, CustomSet)
    assert type(ds_0) is CustomSet
    assert type(ds_1) is CustomSet
    assert type(ds_2) is CustomSet


def test_asdataset_without_factory() -> None:
    np.random.seed(0)
    ds_3 = Weather3.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.array([0, 1]),
        np.array([2, 3]),
        "2026-03-01",
    )
    np.random.seed(0)
    ds_4 = Weather4.new(
        temp=np.random.uniform(273, 293, size=(2, 2)),
        humid=np.random.uniform(0, 100, size=(2, 2)),
        lat=np.array([0, 1]),
        lon=np.array([2, 3]),
        date="2026-03-01",
    )
    xr.testing.assert_equal(ds_3, ds_4)
    assert_type(ds_3, xr.Dataset)
    assert_type(ds_4, xr.Dataset)
    assert type(ds_3) is xr.Dataset
    assert type(ds_4) is xr.Dataset


@mark.parametrize(
    "temp",
    [
        xr.DataArray([[0.0, 1.0]], {"lon": [2]}, ("lon", "lat"), attrs={"units": "K"}),
        xr.Variable("lat", [0.0, 1.0], {"units": "K"}),
        ("lat", [0.0, 1.0]),
        0.0,
    ],
)
def test_asdataset_with_asis(temp: Any) -> None:
    lat = xr.DataArray([0, 1], dims="lat", attrs={"units": "deg"})
    ds = WeatherWithAsis.new(temp, lat)
    xr.testing.assert_identical(ds, xr.Dataset({"temp": temp}, {"lat": lat}))
    assert ds.temp.dtype == np.float64
    assert ds.temp.encoding == {}


@mark.parametrize(
    "temp, lat",
    [
        (xr.DataArray([0.0, 1.0], dims="lat"), np.array([0, 1])),
        (np.array([0.0, 1.0]), xr.DataArray([0, 1], dims="lat")),
    ],
)
def test_asdataset_without_asis(temp: Any, lat: Any) -> None:
    with raises(TypeError, match="ambiguous"):
        WeatherWithoutAsis.new(temp, lat)


@mark.parametrize("temp", [np.array([0.0, 1.0]), 0.0])
def test_asdataset_without_dims(temp: Any) -> None:
    with raises(TypeError, match="Could not convert"):
        WeatherWithoutDims.new(temp)


@mark.parametrize("scalar", [1, 1.0, np.float64(1), np.array(1)])
def test_asdataset_with_broadcast(scalar: Any) -> None:
    lat, array = np.array([0, 1]), np.ones((3, 2))
    expected = xr.Dataset(
        {"temp": (("lon", "lat"), array), "humid": (("lon", "lat"), array)},
        {"area": (("lat", "lon"), array.T), "lat": lat},
    )

    for ds in [
        WeatherWithBroadcast.new(scalar, array, scalar, lat),
        WeatherWithBroadcast.new(array, scalar, scalar, lat),
        WeatherWithBroadcast.new(scalar, scalar, array.T, lat),
    ]:
        xr.testing.assert_identical(ds, expected)
        assert list(ds.data_vars) == ["temp", "humid"]
        assert list(ds.coords) == ["area", "lat"]


def test_asdataset_with_broadcast_and_unknown_size() -> None:
    with raises(ValueError):
        WeatherWithBroadcast.new(0, 0, 0, np.array([0, 1]))


@mark.parametrize("lat", [[0, 1], [0, 1, 2]])
def test_asdataset_with_broadcast_and_asis(lat: Any) -> None:
    temp = xr.DataArray([0.0, 1.0], {"lat": [0, 1]})
    ds = WeatherWithBroadcastAndAsis.new(temp, 1, 2, lat)
    coords = {"area": ("lat", np.ones(len(lat))), "date": 2, "lat": lat}
    xr.testing.assert_identical(ds, xr.Dataset({"temp": temp}, coords))


def test_asdataset_with_broadcast_and_asis_only() -> None:
    temp = xr.DataArray([0.0, 1.0], dims="lat")
    ds = WeatherWithBroadcastAndAsisOnly.new(temp, 1)
    xr.testing.assert_identical(
        ds, xr.Dataset({"temp": temp}, {"area": ("lat", [1, 1])})
    )


def test_asdataset_with_broadcast_and_alignment() -> None:
    temp = xr.DataArray(np.ones((2, 2)), {"lon": [0, 1], "lat": [0, 1]})
    humid = xr.DataArray(np.ones((2, 2)), {"lon": [1, 2], "lat": [1, 2]})
    ds = WeatherWithBroadcastAndAsisData.new(temp, humid, 1)
    expected = xr.Dataset({"temp": temp, "humid": humid})
    xr.testing.assert_identical(ds.drop_vars("wind"), expected)
    xr.testing.assert_identical(
        ds.wind.variable, xr.Variable(("lon", "lat"), np.ones((3, 3)))
    )


@mark.parametrize("lat", [[0, 1], [1, 2, 3]])
def test_asdataset_with_broadcast_and_dataarrays(lat: Any) -> None:
    temp = xr.DataArray([0.0, 1.0, 2.0], {"lat": [0, 1, 2]})
    coord = xr.DataArray(lat, dims="lat")
    ds = WeatherWithBroadcastAndAsisCoord.new(temp, 1, coord)
    expected = xr.Dataset({"temp": temp}, {"lat": coord})
    xr.testing.assert_identical(ds.drop_vars("wind"), expected)
    assert ds.wind.values.tolist() == [1] * len(lat)


def test_asdataset_with_broadcast_and_array() -> None:
    temp, humid = np.zeros((3, 2)), np.array([0, 1])
    ds = WeatherWithBroadcast.new(temp, humid, 1, [0, 1])
    assert ds.humid.dims == ("lon", "lat")
    assert ds.humid.values.tolist() == [[0, 1], [0, 1], [0, 1]]

    with raises(ValueError, match="broadcast"):
        WeatherWithBroadcast.new(temp, np.zeros(3), 1, [0, 1])


@mark.parametrize("humid", [xr.DataArray(0), xr.DataArray([0, 1], dims="lon")])
def test_asdataset_with_broadcast_and_ambiguous_dataarray(humid: Any) -> None:
    with raises(TypeError, match="ambiguous"):
        WeatherWithBroadcast.new(np.zeros((2, 2)), humid, 1, [0, 1])


def test_asdataset_with_nested_lists() -> None:
    ds = WeatherWithObject.new([[0], [1, 2]])
    assert ds.temp.dims == ("lat",)
    assert ds.temp.values.tolist() == [[0], [1, 2]]


def test_asdataset_with_encoding() -> None:
    temp = np.array([0.0, 1.0])
    assert WeatherWithEncoding.new(temp, {"a": 0}).encoding == {"a": 0}
    assert WeatherWithEncoding.new(temp, None).encoding == {}


@mark.parametrize("other", [None, 0, "a", {"a": 0}])
def test_asdataset_with_unused_fields(other: Any) -> None:
    temp = np.array([0.0, 1.0])
    expected = xr.Dataset({"temp": ("lat", temp)})
    ds = WeatherWithUnusedFields.new(temp, other, other, other)
    xr.testing.assert_identical(ds, expected)


# calls that type checkers must reject (unused ignore comments are reported)
if TYPE_CHECKING:
    x: Any = None

    # missing arguments
    Weather0.new()  # type: ignore
    Weather1.new()  # type: ignore
    Weather2.new()  # type: ignore
    Weather3.new()  # type: ignore
    Weather4.new()  # type: ignore

    # wrong type of argument
    Weather0.new(x, x, x, x, 0)  # type: ignore
    Weather1.new(x, x, x, x, 0)  # type: ignore
    Weather2.new(temp=x, humid=x, lat=x, lon=x, date=0)  # type: ignore
    Weather3.new(x, x, x, x, 0)  # type: ignore
    Weather4.new(temp=x, humid=x, lat=x, lon=x, date=0)  # type: ignore

    # unexpected argument (Pydantic ignores it by default)
    Weather0.new(x, x, x, x, "a", unknown=0)  # type: ignore
    Weather1.new(x, x, x, x, "a", unknown=0)  # type: ignore
    Weather3.new(x, x, x, x, "a", unknown=0)  # type: ignore
