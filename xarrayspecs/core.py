__all__ = [
    "AsDataArray",
    "AsDataTree",
    "AsDataset",
    "asdataarray",
    "asdataset",
    "asdatatree",
    "attrs",
    "dims",
    "dtype",
    "encoding",
    "name",
    "node",
    "use",
]

# standard library
from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Any, Literal, Protocol, TypeVar, overload

# dependencies
import typespecs as ts
import xarray as xr
from readonlydict import Items, ReadonlyDict
from typing_extensions import ParamSpec

# submodules
from .convert import to_dataarray, to_dataset, to_datatree, to_specframe

# type hints
P = ParamSpec("P")
T = TypeVar("T", bound=xr.DataArray | xr.Dataset | xr.DataTree)
T_co = TypeVar(
    "T_co",
    bound=xr.DataArray | xr.Dataset | xr.DataTree,
    covariant=True,
)
Use = Literal[
    "attr",
    "attrs",
    "coord",
    "coords",
    "data",
    "data_vars",
    "encoding",
    "factory",
    "name",
]


class HasFactory(Protocol[T_co]):
    @property
    def factory(self) -> Callable[..., T_co]: ...


class HasFactoryType(Protocol[P, T_co]):
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> HasFactory[T_co]: ...


class AsDataArray:
    """Mixin class for Xarray DataArray specifications."""

    @overload
    @classmethod  # pyright: ignore[reportArgumentType]
    def new(cls: HasFactoryType[P, T], *args: P.args, **kwargs: P.kwargs) -> T: ...
    @overload
    @classmethod
    def new(
        cls: Callable[P, Any], *args: P.args, **kwargs: P.kwargs
    ) -> xr.DataArray: ...
    @classmethod
    def new(cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Convert the Xarray specifications to an Xarray DataArray."""
        return asdataarray(cls(*args, **kwargs))


class AsDataset:
    """Mixin class for Xarray Dataset specifications."""

    @overload
    @classmethod  # pyright: ignore[reportArgumentType]
    def new(cls: HasFactoryType[P, T], *args: P.args, **kwargs: P.kwargs) -> T: ...
    @overload
    @classmethod
    def new(cls: Callable[P, Any], *args: P.args, **kwargs: P.kwargs) -> xr.Dataset: ...
    @classmethod
    def new(cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Convert the Xarray specifications to an Xarray Dataset."""
        return asdataset(cls(*args, **kwargs))


class AsDataTree:
    """Mixin class for Xarray DataTree specifications."""

    @overload
    @classmethod  # pyright: ignore[reportArgumentType]
    def new(cls: HasFactoryType[P, T], *args: P.args, **kwargs: P.kwargs) -> T: ...
    @overload
    @classmethod
    def new(
        cls: Callable[P, Any], *args: P.args, **kwargs: P.kwargs
    ) -> xr.DataTree: ...
    @classmethod
    def new(cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Convert the Xarray specifications to an Xarray DataTree."""
        return asdatatree(cls(*args, **kwargs))


@overload
def asdataarray(obj: HasFactory[T], /) -> T: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def asdataarray(obj: Any, /) -> xr.DataArray: ...
def asdataarray(obj: Any, /) -> Any:
    """Convert given Xarray specifications to an Xarray DataArray."""
    return to_dataarray(to_specframe(obj))


@overload
def asdataset(obj: HasFactory[T], /) -> T: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def asdataset(obj: Any, /) -> xr.Dataset: ...
def asdataset(obj: Any, /) -> Any:
    """Convert given Xarray specifications to an Xarray Dataset."""
    return to_dataset(to_specframe(obj))


@overload
def asdatatree(obj: HasFactory[T], /) -> T: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def asdatatree(obj: Any, /) -> xr.DataTree: ...
def asdatatree(obj: Any, /) -> Any:
    """Convert given Xarray specifications to an Xarray DataTree."""
    return to_datatree(to_specframe(obj))


@overload
def attrs(**kwargs: Any) -> ts.Spec: ...
@overload
def attrs(mapping: Mapping[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
@overload
def attrs(iterable: Items[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
def attrs(*args: Any, **kwargs: Any) -> ts.Spec:
    """Returns a type specification for Xarray attributes."""
    return ts.Spec(xarrayspecs_attrs=ReadonlyDict(*args, **kwargs))


@overload
def dims() -> ts.Spec: ...
@overload
def dims(iterable: Iterable[Hashable], /) -> ts.Spec: ...
@overload
def dims(*hashable: Hashable) -> ts.Spec: ...
def dims(*args: Any) -> ts.Spec:
    """Returns a type specification for Xarray dimensions."""
    if len(args) == 1:
        return ts.Spec(xarrayspecs_dims=args[0])
    else:
        return ts.Spec(xarrayspecs_dims=args)


def dtype(dtype: Any | None = None, /) -> ts.Spec:
    """Returns a type specification for Xarray data type."""
    return ts.Spec(xarrayspecs_dtype=dtype)


@overload
def encoding(**kwargs: Any) -> ts.Spec: ...
@overload
def encoding(mapping: Mapping[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
@overload
def encoding(iterable: Items[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
def encoding(*args: Any, **kwargs: Any) -> ts.Spec:
    """Returns a type specification for Xarray encoding."""
    return ts.Spec(xarrayspecs_encoding=ReadonlyDict(*args, **kwargs))


def name(name: Hashable | None = None, /) -> ts.Spec:
    """Returns a type specification for Xarray name."""
    return ts.Spec(xarrayspecs_name=name)


def node(node: str | None = None, /) -> ts.Spec:
    """Returns a type specification for Xarray node."""
    return ts.Spec(xarrayspecs_node=node)


def use(use: Use | None = None, /) -> ts.Spec:
    """Returns a type specification for Xarray use."""
    return ts.Spec(xarrayspecs_use=use)
