"""Type aliases to define Xarray specifications."""

__all__ = [
    "ArrayLike",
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
]

# standard library
from collections.abc import Callable, Hashable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, TypeVar
from typing import Annotated as Ann

# dependencies
import typespecs as ts

# submodules
from .core import dims, dtype, use

# type hints
T = TypeVar("T")
TDims = TypeVar("TDims", covariant=True)  # noqa: PLC0105
TDtype = TypeVar("TDtype", covariant=True)  # noqa: PLC0105


class ArrayLike(Protocol[TDims, TDtype]):
    """Protocol for any data with type hints of dimensions and data type."""

    if not TYPE_CHECKING:

        @classmethod
        def __get_pydantic_core_schema__(cls, *args: Any, **kwargs: Any) -> Any:
            """Return a Pydantic core schema that matches any data."""
            from pydantic_core import core_schema

            return core_schema.any_schema()


# type aliases for Xarray dims and dtype
Dims = Ann[T, dims(ts.ITSELF)]
"""Type alias for Xarray dimensions (e.g., ``Literal["x"]``)."""

Dtype = Ann[T, dtype(ts.ITSELF)]
"""Type alias for Xarray data type (e.g., ``numpy.float64``)."""

ArrayLike = ArrayLike[Dims[TDims], Dtype[TDtype]]  # type: ignore
"""Type alias for any data with Xarray dimensions and data type."""

# type aliases for Xarray use
Attr = Ann[T, use("attr")]
"""Type alias for a single attribute."""

Attrs = Ann[Mapping[Hashable, T] | None, use("attrs")]
"""Type alias for a mapping of names to attributes (ignored if ``None``)."""

Coord = Ann[ArrayLike[TDims, TDtype], use("coord")]
"""Type alias for a single coordinate."""

Coords = Ann[Mapping[Hashable, ArrayLike[TDims, TDtype]] | None, use("coords")]
"""Type alias for a mapping of names to coordinates (ignored if ``None``)."""

Data = Ann[ArrayLike[TDims, TDtype], use("data")]
"""Type alias for a single data variable."""

DataVars = Ann[Mapping[Hashable, ArrayLike[TDims, TDtype]] | None, use("data_vars")]
"""Type alias for a mapping of names to data variables (ignored if ``None``)."""

Encoding = Ann[Mapping[Hashable, T] | None, use("encoding")]
"""Type alias for encoding of the Xarray object (empty if ``None``)."""

Factory = Ann[Callable[..., T], use("factory")]
"""Type alias for a function (or class) to create the Xarray object."""

Name = Ann[T, use("name")]
"""Type alias for a name of the Xarray object (not used for Dataset)."""
