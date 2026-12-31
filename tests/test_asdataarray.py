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
class TempWithUseOnlyCoord(xs.AsDataArray):
    """DataArray specifications with a coordinate that has use only."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    lat: Annotated[Any, xs.use("coord")]


@dataclass
class TempWithCoordDims(xs.AsDataArray):
    """DataArray specifications with dims of a coordinate."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat")]
    lat: Annotated[Any, xs.use("coord"), xs.dims("lat")]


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


@dataclass
class TempWithScalars(xs.AsDataArray):
    """DataArray specifications whose scalars are broadcast."""

    temp: Annotated[xs.Data[tuple[Lon, Lat], Any], xs.broadcast(True)]
    lat: Annotated[xs.Coord[Lat, np.float64], xs.broadcast(True)] = 0
    lon: Annotated[xs.Coord[Lon, Any], xs.broadcast(True)] = 0
    flag: Annotated[
        xs.Coord[tuple[Lon, Lat], Any],
        xs.broadcast(True),
        xs.attrs(long_name="Flag"),
    ] = "good"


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
    da = TempWithUseOnlyCoord.new(temp, np.array([3, 4]))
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
def test_asdataarray_with_variable_like_coord(lat: Any) -> None:
    temp = np.array([0.0, 1.0])
    da = TempWithUseOnlyCoord.new(temp, lat)
    xr.testing.assert_identical(da, xr.DataArray(temp, {"lat": lat}, "lat", "temp"))


def test_asdataarray_with_ambiguous_coord() -> None:
    with raises(TypeError, match="ambiguous"):
        TempWithCoordDims.new(np.array([0.0, 1.0]), xr.DataArray([0, 1], dims="lat"))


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


def test_asdataarray_with_scalar_coords() -> None:
    da = TempWithScalars.new(np.ones((2, 3)))
    xr.testing.assert_identical(
        da,
        xr.DataArray(
            np.ones((2, 3)),
            dims=("lon", "lat"),
            name="temp",
            coords={
                "lat": ("lat", np.zeros(3)),
                "lon": ("lon", np.zeros(2, int)),
                "flag": (
                    ("lon", "lat"),
                    np.full((2, 3), "good"),
                    {"long_name": "Flag"},
                ),
            },
        ),
    )
    assert da.lat.dtype == np.float64


def test_asdataarray_with_scalar_data() -> None:
    da = TempWithScalars.new(1.0, lat=[0, 1, 2], lon=[3, 4])
    assert da.sizes == {"lon": 2, "lat": 3}
    assert (da == 1.0).all()


def test_asdataarray_with_scalar_and_unknown_size() -> None:
    with raises(ValueError, match="'lon'.*unknown"):
        TempWithScalars.new(1.0, lat=[0, 1, 2])


def test_asdataarray_with_scalar_and_dataarray_coords() -> None:
    @dataclass
    class TempWithCoords(xs.AsDataArray):
        temp: Annotated[xs.Data[Lat, Any], xs.broadcast(True)]
        coords: Annotated[Any, xs.use("coords")]
        flag: Annotated[xs.Coord[Lat, Any], xs.broadcast(True)] = 0

    # coordinates are not aligned with each other or with the data
    a = xr.DataArray([1.0, 2.0], {"lat": [0, 1]}, ["lat"])
    b = xr.DataArray([1.0, 2.0], {"lat": [1, 2]}, ["lat"])

    for temp in (0.0, [0.0, 0.0]):
        da = TempWithCoords.new(temp, {"a": a, "b": b})
        assert da.equals(
            xr.DataArray(
                [0.0, 0.0],
                {name: ("lat", [1.0, 2.0]) for name in "ab"}
                | {"flag": ("lat", [0, 0])},
                ["lat"],
            )
        )

    with raises(ValueError):
        TempWithCoords.new([0.0, 0.0], {"a": a[:1]})


def test_asdataarray_with_scalar_and_mismatched_dims() -> None:
    with raises(ValueError, match="number of dimensions"):
        TempWithScalars.new(np.ones(3))


def test_asdataarray_with_unused_scalar_data() -> None:
    @dataclass
    class TempWithUnusedData(xs.AsDataArray):
        unused: Annotated[xs.Data[Lon, Any], xs.broadcast(True)]
        temp: Annotated[xs.Data[Lat, Any], xs.broadcast(True)]
        lat: Annotated[xs.Coord[Lat, Any], xs.broadcast(True)] = 0

    # the unused scalar is ignored even if its size is unknown
    da = TempWithUnusedData.new(0.0, [1.0, 2.0])
    assert da.identical(
        xr.DataArray([1.0, 2.0], {"lat": [0, 0]}, ["lat"], name="temp"),
    )


def test_asdataarray_with_scalar_and_unused_size() -> None:
    @dataclass
    class TempWithUnusedSize(xs.AsDataArray):
        unused: xs.Data[Lat, Any]
        temp: Annotated[xs.Data[Lat, Any], xs.broadcast(True)]

    # the size of the unused data is not used
    with raises(ValueError, match="'lat'.*unknown"):
        TempWithUnusedSize.new([1.0, 2.0], 0.0)


@mark.parametrize("specs", [[], [xs.broadcast()], [xs.broadcast(False)]])
def test_asdataarray_without_broadcast(specs: Any) -> None:
    @dataclass
    class TempWithoutBroadcast(xs.AsDataArray):
        temp: xs.Data[tuple[Lon, Lat], Any]
        lat: Annotated[xs.Coord[Lat, Any], xs.name("lat"), *specs] = 0

    with raises(ValueError):
        TempWithoutBroadcast.new(np.ones((2, 3)))
