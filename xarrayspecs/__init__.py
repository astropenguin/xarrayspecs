"""Xarray specifications via type hints."""

__all__ = [
    "ArrayLike",
    "AsDataArray",
    "AsDataTree",
    "AsDataset",
    "Attr",
    "Attrs",
    "Coord",
    "Coords",
    "Data",
    "DataVars",
    "Dims",
    "Dtype",
    "Encoding",
    "Factory",
    "Name",
    "asdataarray",
    "asdataset",
    "asdatatree",
    "asis",
    "attrs",
    "broadcast",
    "convert",
    "core",
    "dims",
    "dtype",
    "encoding",
    "name",
    "node",
    "typing",
    "use",
]
__version__ = "0.12.1"

# submodules
from . import convert, core, typing
from .core import *
from .typing import *
