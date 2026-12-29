# standard library
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, assert_type

# dependencies
import numpy as np
import pytest
import xarray as xr
import xarrayspecs as xs
from numpy.typing import NDArray
from pydantic import BaseModel

# type hints
Lat = Literal["lat"]
Lon = Literal["lon"]
Temp0 = Annotated[
    NDArray[Any],
    xs.use("data"),
    xs.name("temp"),
    xs.dims("lon", "lat"),
    xs.dtype(np.float64),
    xs.attrs(long_name="Temperature", units="K"),
]
Humid0 = Annotated[
    NDArray[Any],
    xs.use("data"),
    xs.name("humid"),
    xs.dims("lon", "lat"),
    xs.dtype(np.float64),
    xs.attrs(long_name="Humidity", units="%"),
]
Lat0 = Annotated[
    NDArray[Any],
    xs.use("coord"),
    xs.name("lat"),
    xs.dims("lat"),
    xs.dtype(np.float64),
    xs.attrs(long_name="Latitude", units="deg"),
]
Lon0 = Annotated[
    NDArray[Any],
    xs.use("coord"),
    xs.name("lon"),
    xs.dims("lon"),
    xs.dtype(np.float64),
    xs.attrs(long_name="Longitude", units="deg"),
]
Date0 = Annotated[str, xs.use("attr"), xs.name("date")]
Temp1 = Annotated[
    xs.Data[tuple[Lon, Lat], np.float64],
    xs.name("temp"),
    xs.attrs(long_name="Temperature", units="K"),
]
Humid1 = Annotated[
    xs.Data[tuple[Lon, Lat], np.float64],
    xs.name("humid"),
    xs.attrs(long_name="Humidity", units="%"),
]
Lat1 = Annotated[
    xs.Coord[Lat, np.float64],
    xs.name("lat"),
    xs.attrs(long_name="Latitude", units="deg"),
]
Lon1 = Annotated[
    xs.Coord[Lon, np.float64],
    xs.name("lon"),
    xs.attrs(long_name="Longitude", units="deg"),
]
Date1 = Annotated[xs.Attr[str], xs.name("date")]


class CustomTree(xr.DataTree):
    __slots__ = ()


@dataclass
class Weathers0(xs.AsDataTree):
    """DataTree specifications using functions, with a factory."""

    temp_0: Annotated[Temp0, xs.node("/0")]
    temp_1: Annotated[Temp0, xs.node("/1")]
    humid_0: Annotated[Humid0, xs.node("/0")]
    humid_1: Annotated[Humid0, xs.node("/1")]
    lat_0: Annotated[Lat0, xs.node("/0")]
    lat_1: Annotated[Lat0, xs.node("/1")]
    lon_0: Annotated[Lon0, xs.node("/0")]
    lon_1: Annotated[Lon0, xs.node("/1")]
    date_0: Annotated[Date0, xs.node("/0")]
    date_1: Annotated[Date0, xs.node("/1")]
    factory: Annotated[type[CustomTree], xs.use("factory")] = CustomTree


@dataclass
class Weathers1(xs.AsDataTree):
    """DataTree specifications using type aliases, with a factory."""

    temp_0: Annotated[Temp1, xs.node("/0")]
    temp_1: Annotated[Temp1, xs.node("/1")]
    humid_0: Annotated[Humid1, xs.node("/0")]
    humid_1: Annotated[Humid1, xs.node("/1")]
    lat_0: Annotated[Lat1, xs.node("/0")]
    lat_1: Annotated[Lat1, xs.node("/1")]
    lon_0: Annotated[Lon1, xs.node("/0")]
    lon_1: Annotated[Lon1, xs.node("/1")]
    date_0: Annotated[Date1, xs.node("/0")]
    date_1: Annotated[Date1, xs.node("/1")]
    factory: xs.Factory[CustomTree] = CustomTree


class Weathers2(BaseModel, xs.AsDataTree):
    """DataTree specifications using type aliases and Pydantic, with a factory."""

    temp_0: Annotated[Temp1, xs.node("/0")]
    temp_1: Annotated[Temp1, xs.node("/1")]
    humid_0: Annotated[Humid1, xs.node("/0")]
    humid_1: Annotated[Humid1, xs.node("/1")]
    lat_0: Annotated[Lat1, xs.node("/0")]
    lat_1: Annotated[Lat1, xs.node("/1")]
    lon_0: Annotated[Lon1, xs.node("/0")]
    lon_1: Annotated[Lon1, xs.node("/1")]
    date_0: Annotated[Date1, xs.node("/0")]
    date_1: Annotated[Date1, xs.node("/1")]
    factory: xs.Factory[CustomTree] = CustomTree


@dataclass
class Weathers3(xs.AsDataTree):
    """DataTree specifications using type aliases, without a factory."""

    temp_0: Annotated[Temp1, xs.node("/0")]
    temp_1: Annotated[Temp1, xs.node("/1")]
    humid_0: Annotated[Humid1, xs.node("/0")]
    humid_1: Annotated[Humid1, xs.node("/1")]
    lat_0: Annotated[Lat1, xs.node("/0")]
    lat_1: Annotated[Lat1, xs.node("/1")]
    lon_0: Annotated[Lon1, xs.node("/0")]
    lon_1: Annotated[Lon1, xs.node("/1")]
    date_0: Annotated[Date1, xs.node("/0")]
    date_1: Annotated[Date1, xs.node("/1")]


class Weathers4(BaseModel, xs.AsDataTree):
    """DataTree specifications using type aliases and Pydantic, without a factory."""

    temp_0: Annotated[Temp1, xs.node("/0")]
    temp_1: Annotated[Temp1, xs.node("/1")]
    humid_0: Annotated[Humid1, xs.node("/0")]
    humid_1: Annotated[Humid1, xs.node("/1")]
    lat_0: Annotated[Lat1, xs.node("/0")]
    lat_1: Annotated[Lat1, xs.node("/1")]
    lon_0: Annotated[Lon1, xs.node("/0")]
    lon_1: Annotated[Lon1, xs.node("/1")]
    date_0: Annotated[Date1, xs.node("/0")]
    date_1: Annotated[Date1, xs.node("/1")]


@dataclass
class Unspecified(xs.AsDataTree):
    """DataTree specifications without dims, attrs, and encoding."""

    temp: Annotated[Any, xs.use("data"), xs.node("/0")]
    lat: Annotated[Any, xs.use("coord"), xs.node("/0")]


@dataclass
class WithEncoding(xs.AsDataTree):
    """DataTree specifications with encoding."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/")]
    encoding: Annotated[xs.Encoding[Any], xs.node("/")]


@dataclass
class WithNodes(xs.AsDataTree):
    """DataTree specifications with Dataset or DataTree as nodes."""

    node_0: Annotated[xr.Dataset, xs.use("node"), xs.node("/")]
    node_1: Annotated[xr.Dataset | xr.DataTree, xs.use("node"), xs.node("/1")]
    temp: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/2")]
    name: Annotated[str, xs.use("name"), xs.node("/")] = "weathers"
    other: Annotated[Any, xs.node("/")] = None


@dataclass
class WithNodeOnly(xs.AsDataTree):
    """DataTree specifications with a Dataset or DataTree as a node."""

    node: Annotated[Any, xs.use("node"), xs.node("/a")]


@dataclass
class WithoutPath(xs.AsDataTree):
    """DataTree specifications with a node whose path is not specified."""

    node: Annotated[Any, xs.use("node")]


@dataclass
class WithoutUse(xs.AsDataTree):
    """DataTree specifications with fields without use."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/")]
    other_0: Annotated[Any, xs.node("/")]
    other_1: Annotated[Any, xs.use(), xs.node("/")]
    other_2: Annotated[Any, xs.use(None), xs.node("/")]


def test_asdatatree() -> None:
    np.random.seed(0)
    dt_0 = Weathers0.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.arange(2),
        np.arange(2) + 1,
        np.arange(2),
        np.arange(2) + 1,
        "2026-03-01",
        "2026-03-01",
    )
    np.random.seed(0)
    dt_1 = Weathers1.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.arange(2),
        np.arange(2) + 1,
        np.arange(2),
        np.arange(2) + 1,
        "2026-03-01",
        "2026-03-01",
    )
    np.random.seed(0)
    dt_2 = Weathers2.new(
        temp_0=np.random.uniform(273, 293, size=(2, 2)),
        temp_1=np.random.uniform(273, 293, size=(2, 2)),
        humid_0=np.random.uniform(0, 100, size=(2, 2)),
        humid_1=np.random.uniform(0, 100, size=(2, 2)),
        lat_0=np.arange(2),
        lat_1=np.arange(2) + 1,
        lon_0=np.arange(2),
        lon_1=np.arange(2) + 1,
        date_0="2026-03-01",
        date_1="2026-03-01",
    )
    xr.testing.assert_equal(dt_0, dt_1)
    xr.testing.assert_equal(dt_0, dt_2)
    assert_type(dt_0, CustomTree)
    assert_type(dt_1, CustomTree)
    assert_type(dt_2, CustomTree)
    assert type(dt_0) is CustomTree
    assert type(dt_1) is CustomTree
    assert type(dt_2) is CustomTree


def test_asdatatree_without_factory() -> None:
    np.random.seed(0)
    dt_3 = Weathers3.new(
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(273, 293, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.random.uniform(0, 100, size=(2, 2)),
        np.arange(2),
        np.arange(2) + 1,
        np.arange(2),
        np.arange(2) + 1,
        "2026-03-01",
        "2026-03-01",
    )
    np.random.seed(0)
    dt_4 = Weathers4.new(
        temp_0=np.random.uniform(273, 293, size=(2, 2)),
        temp_1=np.random.uniform(273, 293, size=(2, 2)),
        humid_0=np.random.uniform(0, 100, size=(2, 2)),
        humid_1=np.random.uniform(0, 100, size=(2, 2)),
        lat_0=np.arange(2),
        lat_1=np.arange(2) + 1,
        lon_0=np.arange(2),
        lon_1=np.arange(2) + 1,
        date_0="2026-03-01",
        date_1="2026-03-01",
    )
    xr.testing.assert_equal(dt_3, dt_4)
    assert_type(dt_3, xr.DataTree)
    assert_type(dt_4, xr.DataTree)
    assert type(dt_3) is xr.DataTree
    assert type(dt_4) is xr.DataTree


def test_asdatatree_with_dataarray() -> None:
    lat = xr.DataArray([0, 1], dims="lat", attrs={"units": "deg"})
    temp = xr.DataArray([0.0, 1.0], dims="lat", attrs={"units": "K"})
    dt = Unspecified.new(temp, lat)
    ds = xr.Dataset({"temp": temp}, {"lat": lat})
    xr.testing.assert_identical(dt["/0"].to_dataset(), ds)


def test_asdatatree_with_encoding() -> None:
    temp = np.array([0.0, 1.0])
    assert WithEncoding.new(temp, {"a": 0}).encoding == {"a": 0}
    assert WithEncoding.new(temp, None).encoding == {}


def test_asdatatree_with_dataset() -> None:
    ds = xr.Dataset(
        {"temp": ("lat", [0.0, 1.0], {"units": "K"})},
        {"lat": [0, 1], "lon": [2, 3, 4]},
        {"date": "2026-03-01"},
    )
    ds.encoding = {"a": 0}
    dt = WithNodes.new(ds, ds, np.array([0.0, 1.0]))
    ds_2 = xr.Dataset({"temp": ("lat", [0.0, 1.0])})
    expected = xr.DataTree.from_dict({"/": ds, "/1": ds, "/2": ds_2}, name="weathers")
    xr.testing.assert_identical(dt, expected)
    assert dt["/1"].encoding == {"a": 0}
    dt["/1"].attrs["date"] = "2026-03-02"
    dt["/1"].encoding["a"] = 1
    assert ds.attrs == {"date": "2026-03-01"}
    assert ds.encoding == {"a": 0}


def test_asdatatree_with_datatree() -> None:
    ds = xr.Dataset({"temp": ("lat", [0.0, 1.0])})
    dt = xr.DataTree.from_dict({"/": ds, "/b": ds})
    expected = xr.DataTree.from_dict({"/a": ds, "/a/b": ds})
    xr.testing.assert_identical(WithNodeOnly.new(dt), expected)
    assert dt.parent is None


@pytest.mark.parametrize(
    "use",
    ["attr", "attrs", "coord", "coords", "data", "data_vars"]
    + ["encoding", "factory", "node"],
)
def test_asdatatree_with_duplicated_node(use: Any) -> None:
    @dataclass
    class Duplicated(xs.AsDataTree):
        node: Annotated[Any, xs.use("node"), xs.node("/a")]
        other: Annotated[Any, xs.use(use), xs.node("/a")]

    with pytest.raises(ValueError, match="'/a' is defined more than once"):
        Duplicated.new(xr.Dataset(), None)


@pytest.mark.parametrize(
    "spec",
    [xs.dims("lat"), xs.dtype(np.float64), xs.attrs(a=0), xs.encoding(a=0)],
)
def test_asdatatree_with_specified_node(spec: Any) -> None:
    @dataclass
    class Specified(xs.AsDataTree):
        node: Annotated[Any, xs.use("node"), xs.node("/a"), spec]

    with pytest.raises(ValueError, match="cannot be specified"):
        Specified.new(xr.Dataset())


def test_asdatatree_with_node_without_path() -> None:
    with pytest.raises(ValueError, match="Path of the node is not specified"):
        WithoutPath.new(xr.Dataset())


@pytest.mark.parametrize("node", [None, 0, {}, xr.DataArray(0)])
def test_asdatatree_with_wrong_node(node: Any) -> None:
    with pytest.raises(TypeError, match="must be a Dataset or DataTree"):
        WithNodeOnly.new(node)


@pytest.mark.parametrize("other", [None, 0, "a", {"a": 0}])
def test_asdatatree_without_use(other: Any) -> None:
    temp = np.array([0.0, 1.0])
    expected = xr.DataTree(xr.Dataset({"temp": ("lat", temp)}))
    xr.testing.assert_identical(WithoutUse.new(temp, other, other, other), expected)


# calls that type checkers must reject (unused ignore comments are reported)
if TYPE_CHECKING:
    x: Any = None

    # missing arguments
    Weathers0.new()  # type: ignore
    Weathers1.new()  # type: ignore
    Weathers2.new()  # type: ignore
    Weathers3.new()  # type: ignore
    Weathers4.new()  # type: ignore

    # wrong type of argument
    Weathers0.new(x, x, x, x, x, x, x, x, x, 0)  # type: ignore
    Weathers1.new(x, x, x, x, x, x, x, x, x, 0)  # type: ignore
    Weathers3.new(x, x, x, x, x, x, x, x, x, 0)  # type: ignore

    # unexpected argument
    Weathers0.new(x, x, x, x, x, x, x, x, "a", "a", unknown=0)  # type: ignore
    Weathers1.new(x, x, x, x, x, x, x, x, "a", "a", unknown=0)  # type: ignore
    Weathers3.new(x, x, x, x, x, x, x, x, "a", "a", unknown=0)  # type: ignore
