# standard library
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, assert_type

# dependencies
import numpy as np
import xarray as xr
import xarrayspecs as xs
from numpy.typing import NDArray
from pydantic import BaseModel

# type hints
Lat = Literal["lat"]
Lon = Literal["lon"]


class CustomSet(xr.Dataset):
    __slots__ = ()


@dataclass
class Weather0(xs.AsDataset):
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
    temp: xs.Data[Lon, np.float64]
    date: xs.Attr[str] = "2026-03-01"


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
    ds = Weather3.new(np.zeros(1))
    assert_type(ds, xr.Dataset)
    assert type(ds) is xr.Dataset


# calls that type checkers must reject (unused ignore comments are reported)
if TYPE_CHECKING:
    Weather1.new()  # type: ignore
    Weather2.new()  # type: ignore
    Weather3.new()  # type: ignore
    Weather3.new(np.zeros(1), date=0)  # type: ignore
    Weather3.new(np.zeros(1), unknown=0)  # type: ignore
