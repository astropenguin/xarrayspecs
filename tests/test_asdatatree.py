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
class WeathersWithAsis(xs.AsDataTree):
    """DataTree specifications with fields used as is (others are ignored)."""

    temp: Annotated[
        Any,
        xs.use("data"),
        xs.node("/0"),
        xs.dims("x"),
        xs.dtype(np.float32),
        xs.attrs(a=0),
        xs.encoding(a=0),
        xs.asis(True),
    ]
    lat: Annotated[
        Any,
        xs.use("coord"),
        xs.node("/0"),
        xs.dims("x"),
        xs.dtype(np.float32),
        xs.attrs(a=0),
        xs.encoding(a=0),
        xs.asis(True),
    ]


@dataclass
class WeathersWithBroadcast(xs.AsDataTree):
    """DataTree specifications with fields to be broadcast in each node."""

    temp_0: Annotated[Any, xs.use("data"), xs.node("/0"), xs.dims("lat")]
    temp_1: Annotated[Any, xs.use("data"), xs.node("/1"), xs.dims("lat")]
    area_0: Annotated[
        Any,
        xs.use("coord"),
        xs.node("/0"),
        xs.dims("lat"),
        xs.broadcast(True),
    ]
    area_1: Annotated[
        Any,
        xs.use("coord"),
        xs.node("/1"),
        xs.dims("lat"),
        xs.broadcast(True),
    ]


@dataclass
class WeathersWithEncoding(xs.AsDataTree):
    """DataTree specifications with encoding."""

    temp: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/")]
    encoding: Annotated[xs.Encoding[Any], xs.node("/")]


@dataclass
class WeathersWithNodeEncodings(xs.AsDataTree):
    """DataTree specifications with encoding of the tree and each node."""

    temp_0: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/")]
    temp_1: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/1")]
    encoding: xs.Encoding[Any]
    encoding_0: Annotated[xs.Encoding[Any], xs.node("/")]
    encoding_1: Annotated[xs.Encoding[Any], xs.node("/1")]


@dataclass
class WeathersWithNodeFactories(xs.AsDataTree):
    """DataTree specifications with a factory of the tree and each node."""

    temp_0: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/")]
    temp_1: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/1")]
    factory: Annotated[Any, xs.use("factory")]
    factory_0: Annotated[Any, xs.use("factory"), xs.node("/")]
    factory_1: Annotated[Any, xs.use("factory"), xs.node("/1")]


@dataclass
class WeathersWithNodeNames(xs.AsDataTree):
    """DataTree specifications with a name of the tree and each node."""

    temp_0: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/")]
    temp_1: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/1")]
    name: Annotated[Any, xs.use("name")]
    name_0: Annotated[Any, xs.use("name"), xs.node("/")]
    name_1: Annotated[Any, xs.use("name"), xs.node("/1")]


@dataclass
class WeathersWithNode(xs.AsDataTree):
    """DataTree specifications with a node used as is (others are ignored)."""

    node: Annotated[
        Any,
        xs.use("node"),
        xs.node("/a"),
        xs.dims("x"),
        xs.dtype(np.float32),
        xs.attrs(a=0),
        xs.encoding(a=0),
    ]


@dataclass
class WeathersWithSameNodes(xs.AsDataTree):
    """DataTree specifications with multiple Datasets as the same node."""

    node_0: Annotated[xr.Dataset, xs.use("node"), xs.node("/a")]
    node_1: Annotated[xr.Dataset, xs.use("node"), xs.node("/a")]


@dataclass
class WeathersWithRootNode(xs.AsDataTree):
    """DataTree specifications with a Dataset or DataTree as the root node."""

    node: Annotated[Any, xs.use("node"), xs.node("/")]
    temp: Annotated[Any, xs.use("data"), xs.dims("lat"), xs.node("/a")]
    encoding: xs.Encoding[Any]
    name: Annotated[str, xs.use("name")] = "tree"
    other: Annotated[Any, xs.node("/")] = None


@dataclass
class WeathersWithUnusedFields(xs.AsDataTree):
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


def test_asdatatree_with_asis() -> None:
    lat = xr.DataArray([0, 1], dims="lat", attrs={"units": "deg"})
    temp = xr.DataArray([0.0, 1.0], dims="lat", attrs={"units": "K"})
    dt = WeathersWithAsis.new(temp, lat)
    ds = xr.Dataset({"temp": temp}, {"lat": lat})
    xr.testing.assert_identical(dt["/0"].to_dataset(), ds)


def test_asdatatree_with_broadcast() -> None:
    dt = WeathersWithBroadcast.new(np.zeros(2), np.zeros(3), 1, 1)
    assert dt["/0/area_0"].shape == (2,)
    assert dt["/1/area_1"].shape == (3,)


def test_asdatatree_with_encoding() -> None:
    temp = np.array([0.0, 1.0])
    assert WeathersWithEncoding.new(temp, {"a": 0}).encoding == {"a": 0}
    assert WeathersWithEncoding.new(temp, None).encoding == {}


@mark.parametrize(
    ("encodings", "expected_0", "expected_1"),
    [
        (({"a": 0}, None, None), {"a": 0}, {}),
        ((None, {"b": 1}, None), {"b": 1}, {}),
        ((None, None, {"c": 2}), {}, {"c": 2}),
        (({"a": 0}, {"b": 1}, {"c": 2}), {"a": 0, "b": 1}, {"c": 2}),
        (({"a": 0}, {"a": 1}, {"a": 2}), {"a": 0}, {"a": 2}),
    ],
)
def test_asdatatree_with_node_encodings(
    encodings: Any,
    expected_0: Any,
    expected_1: Any,
) -> None:
    temp = np.array([0.0, 1.0])
    dt = WeathersWithNodeEncodings.new(temp, temp, *encodings)
    assert dt.encoding == expected_0
    assert dt["/1"].encoding == expected_1


def test_asdatatree_with_node_factories() -> None:
    def factory_0(*args: Any) -> xr.Dataset:
        return xr.Dataset(*args).assign_attrs(node=0)

    def factory_1(*args: Any) -> xr.Dataset:
        return xr.Dataset(*args).assign_attrs(node=1)

    temp = np.array([0.0, 1.0])
    dt = WeathersWithNodeFactories.new(temp, temp, CustomTree, factory_0, factory_1)
    assert type(dt) is CustomTree
    assert dt.attrs == {"node": 0}
    assert dt["/1"].attrs == {"node": 1}


def test_asdatatree_with_node_names() -> None:
    temp = np.array([0.0, 1.0])
    dt = WeathersWithNodeNames.new(temp, temp, "tree", "node_0", "node_1")
    assert dt.name == "tree"
    assert dt["/1"].name == "1"


def test_asdatatree_with_dataset() -> None:
    ds = xr.Dataset(
        {"temp": ("lat", [0.0, 1.0], {"units": "K"})},
        {"lat": [0, 1], "lon": [2, 3, 4]},
        {"date": "2026-03-01"},
    )
    ds.encoding = {"a": 0}
    dt = WeathersWithNode.new(ds)
    xr.testing.assert_identical(dt, xr.DataTree.from_dict({"/a": ds}))
    assert dt["/a"].encoding == {"a": 0}


def test_asdatatree_with_datatree() -> None:
    ds_0 = xr.Dataset({"temp": ("lat", [0.0, 1.0])})
    ds_1 = xr.Dataset({"humid": ("lat", [2.0, 3.0])})
    dt = WeathersWithNode.new(xr.DataTree.from_dict({"/": ds_0, "/b": ds_1}))
    expected = xr.DataTree.from_dict({"/a": ds_0, "/a/b": ds_1})
    xr.testing.assert_identical(dt, expected)


@mark.parametrize("as_datatree", [True, False])
def test_asdatatree_with_root_node(as_datatree: bool) -> None:
    ds_0 = xr.Dataset({"temp": ("lat", [0.0, 1.0])})
    ds_1 = xr.Dataset({"temp": ("lat", [2.0, 3.0])})
    node = xr.DataTree(ds_0) if as_datatree else ds_0.copy()
    node.encoding = {"a": 0}
    dt = WeathersWithRootNode.new(node, np.array([2.0, 3.0]), {"b": 1})
    expected = xr.DataTree.from_dict({"/": ds_0, "/a": ds_1}, name="tree")
    xr.testing.assert_identical(dt, expected)
    assert dt.encoding == {"a": 0, "b": 1}
    assert node.encoding == {"a": 0}


def test_asdatatree_with_same_nodes() -> None:
    ds_0 = xr.Dataset({"temp": ("lat", [0.0, 1.0])})
    ds_1 = xr.Dataset({"humid": ("lat", [2.0, 3.0])})
    dt = WeathersWithSameNodes.new(ds_0, ds_1)
    xr.testing.assert_identical(dt, xr.DataTree.from_dict({"/a": ds_1}))


@mark.parametrize("node_first", [True, False])
@mark.parametrize(
    "use",
    [
        "attr",
        "attrs",
        "coord",
        "coords",
        "data",
        "data_vars",
        "encoding",
        "factory",
        "name",
    ],
)
def test_asdatatree_with_mixed_uses(use: Any, node_first: bool) -> None:
    use_0, use_1 = ("node", use) if node_first else (use, "node")

    @dataclass
    class WeathersWithMixedUses(xs.AsDataTree):
        a: Annotated[Any, xs.use(use_0), xs.node("/a")]
        b: Annotated[Any, xs.use(use_1), xs.node("/a")]

    with raises(ValueError, match="same node '/a'"):
        WeathersWithMixedUses.new(None, None)


def test_asdatatree_with_empty_node() -> None:
    dt = WeathersWithNode.new(None)
    xr.testing.assert_identical(dt, xr.DataTree.from_dict({"/a": None}))


@mark.parametrize("other", [None, 0, "a", {"a": 0}])
def test_asdatatree_with_unused_fields(other: Any) -> None:
    temp = np.array([0.0, 1.0])
    expected = xr.DataTree(xr.Dataset({"temp": ("lat", temp)}))
    dt = WeathersWithUnusedFields.new(temp, other, other, other)
    xr.testing.assert_identical(dt, expected)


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
