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
class WeatherWithUseOnly(xs.AsDataset):
    """Dataset specifications with fields that have use only."""

    temp: Annotated[Any, xs.use("data")]
    lat: Annotated[Any, xs.use("coord")]


@dataclass
class WeatherWithDataDtype(xs.AsDataset):
    """Dataset specifications with dtype of a data variable."""

    temp: Annotated[Any, xs.use("data"), xs.dtype(np.float32)]


@dataclass
class WeatherWithDataDims(xs.AsDataset):
    """Dataset specifications with dims of a data variable."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]


@dataclass
class WeatherWithDataAttrs(xs.AsDataset):
    """Dataset specifications with attrs of a data variable."""

    temp: Annotated[Any, xs.use("data"), xs.attrs(units="K")]


@dataclass
class WeatherWithDataEncoding(xs.AsDataset):
    """Dataset specifications with encoding of a data variable."""

    temp: Annotated[Any, xs.use("data"), xs.encoding(dtype="int16")]


@dataclass
class WeatherWithCoordDims(xs.AsDataset):
    """Dataset specifications with dims of a coordinate."""

    lat: Annotated[Any, xs.use("coord"), xs.dims("lat")]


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


@dataclass
class WeatherWithScalars(xs.AsDataset):
    """Dataset specifications whose scalars are broadcast."""

    temp: Annotated[Any, xs.use("data")]
    humid: Annotated[xs.Data[tuple[Lon, Lat], Any], xs.broadcast(True)] = 0.5
    lat: Annotated[xs.Coord[Lat, Any], xs.broadcast(True)] = 0
    others: Annotated[xs.Coords[Lon, Any], xs.broadcast(True)] = None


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


def test_asdataset_with_dataarray() -> None:
    lat = xr.DataArray([0, 1], dims="lat", attrs={"units": "deg"})
    lon = xr.DataArray([2, 3], dims="lon", attrs={"units": "deg"})
    temp = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("lon", "lat"),
        coords={"lon": lon},
        attrs={"units": "K"},
    )
    ds = WeatherWithUseOnly.new(temp, lat)
    xr.testing.assert_identical(ds, xr.Dataset({"temp": temp}, {"lat": lat}))
    assert ds.temp.dims == ("lon", "lat")
    assert ds.temp.attrs == {"units": "K"}
    assert set(ds.coords) == {"lat", "lon"}


def test_asdataset_with_dataarray_and_dtype() -> None:
    temp = xr.DataArray([0.0, 1.0], dims="lat", attrs={"units": "K"})
    ds = WeatherWithDataDtype.new(temp)
    xr.testing.assert_identical(ds.temp, temp.astype(np.float32).rename("temp"))
    assert ds.temp.dtype == np.float32
    assert temp.dtype == np.float64


@mark.parametrize(
    "temp",
    [
        xr.Variable("lat", [0.0, 1.0], {"units": "K"}),
        ("lat", [0.0, 1.0]),
        0.0,
    ],
)
def test_asdataset_with_variable_like_data(temp: Any) -> None:
    lat = np.array([0, 1])
    ds = WeatherWithUseOnly.new(temp, lat)
    xr.testing.assert_identical(ds, xr.Dataset({"temp": temp}, {"lat": lat}))


@mark.parametrize(
    "spec",
    [
        WeatherWithDataDims,
        WeatherWithDataAttrs,
        WeatherWithDataEncoding,
        WeatherWithCoordDims,
    ],
)
def test_asdataset_with_ambiguous_dataarray(spec: Any) -> None:
    with raises(TypeError, match="ambiguous"):
        spec.new(xr.DataArray([0.0, 1.0], dims="lat"))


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


def test_asdataset_with_scalars() -> None:
    # sizes are taken from the DataArray
    temp = xr.DataArray(np.ones((2, 3)), dims=("lon", "lat"))
    ds = WeatherWithScalars.new(temp, others={"lon": 1, "station": "A"})
    xr.testing.assert_identical(
        ds,
        xr.Dataset(
            {"temp": temp, "humid": (("lon", "lat"), np.full((2, 3), 0.5))},
            {
                "lat": ("lat", [0, 0, 0]),
                "lon": ("lon", [1, 1]),
                "station": ("lon", ["A", "A"]),
            },
        ),
    )


@mark.parametrize(
    "humid",
    [
        0.5,
        np.float64(0.5),
        np.array(0.5),
        xr.DataArray(0.5, {"lat": 0}, attrs={"units": "%"}),
        xr.Variable((), 0.5),
        {"a": 0.5},
    ],
)
def test_asdataset_with_scalar_like_data(humid: Any) -> None:
    temp = xr.DataArray(np.ones((2, 3)), dims=("lon", "lat"))
    ds = WeatherWithScalars.new(temp, humid)
    value = humid if isinstance(humid, dict) else 0.5

    assert ds.humid.shape == (2, 3)
    assert ds.humid.attrs == {}
    assert all(item == value for item in ds.humid.values.flat)


def test_asdataset_with_scalar_and_alignment() -> None:
    @dataclass
    class WeatherWithAlignment(xs.AsDataset):
        temp: Annotated[Any, xs.use("data")]
        wind: Annotated[Any, xs.use("data")]
        humid: Annotated[xs.Data[Lat, Any], xs.broadcast(True)]
        coords: Annotated[Any, xs.use("coords")] = None

    temp = xr.DataArray([1.0, 2.0], {"lat": [0, 1]}, ["lat"])
    wind = xr.DataArray([1.0, 2.0], {"lat": [1, 2]}, ["lat"])

    # data variables are aligned with each other
    ds = WeatherWithAlignment.new(temp, wind, 0.5)
    assert ds.sizes == {"lat": 3}
    assert ds.humid.identical(
        xr.DataArray([0.5] * 3, {"lat": [0, 1, 2]}, ["lat"], name="humid")
    )

    # data variables are aligned with the coordinate
    ds = WeatherWithAlignment.new(temp, wind, 0.5, {"lat": temp.lat[:1]})
    assert ds.sizes == {"lat": 1}
    assert ds.humid.shape == (1,)


def test_asdataset_with_scalar_coord_and_dataarray() -> None:
    @dataclass
    class WeatherWithScalarCoord(xs.AsDataset):
        temp: Annotated[Any, xs.use("data")]
        lat: Annotated[xs.Coord[Lat, Any], xs.broadcast(True)] = 0

    # the data variable is not aligned with the scalar coordinate
    temp = xr.DataArray([1.0, 2.0], {"lat": [0, 1]}, ["lat"])
    assert WeatherWithScalarCoord.new(temp).identical(
        xr.Dataset({"temp": ("lat", [1.0, 2.0])}, {"lat": [0, 0]})
    )


def test_asdataset_with_scalar_and_unknown_size() -> None:
    with raises(ValueError, match="'lat'.*unknown"):
        WeatherWithScalars.new(1.0)


def test_asdataset_with_scalar_and_mismatched_dims() -> None:
    @dataclass
    class WeatherWithMismatch(xs.AsDataset):
        temp: xs.Data[tuple[Lon, Lat], Any]
        humid: Annotated[xs.Data[Lon, Any], xs.broadcast(True)] = 0.5

    with raises(ValueError, match="'temp'"):
        WeatherWithMismatch.new(np.ones(3))
