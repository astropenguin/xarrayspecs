"""Core features to define and convert Xarray specifications."""

__all__ = [
    "AsDataArray",
    "AsDataTree",
    "AsDataset",
    "asdataarray",
    "asdataset",
    "asdatatree",
    "asis",
    "attrs",
    "broadcast",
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
    "node",
]
"""Type alias for Xarray uses. See ``use`` for details."""


class HasFactory(Protocol[T_co]):
    """Protocol for objects that have a factory of an Xarray object."""

    @property
    def factory(self) -> Callable[..., T_co]:
        """Function (or class) to create the Xarray object."""
        ...


class HasFactoryType(Protocol[P, T_co]):
    """Protocol for classes whose instances have a factory of an Xarray object."""

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> HasFactory[T_co]: ...


class AsDataArray:
    """Mixin class for Xarray DataArray specifications.

    It adds the ``new`` class method that creates an Xarray DataArray
    to a class with Xarray specifications (e.g., dataclass).
    """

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
        """Create an Xarray DataArray from the Xarray specifications.

        ``DataArraySpecs.new(*args, **kwargs)`` is equivalent to
        ``asdataarray(DataArraySpecs(*args, **kwargs))``,
        where ``DataArraySpecs`` is a class that inherits this class.

        Args:
            *args: Positional arguments to create an instance of the class.
            **kwargs: Keyword arguments to create an instance of the class.

        Returns:
            Xarray DataArray created from the instance.
        """
        return asdataarray(cls(*args, **kwargs))


class AsDataset:
    """Mixin class for Xarray Dataset specifications.

    It adds the ``new`` class method that creates an Xarray Dataset
    to a class with Xarray specifications (e.g., dataclass).
    """

    @overload
    @classmethod  # pyright: ignore[reportArgumentType]
    def new(cls: HasFactoryType[P, T], *args: P.args, **kwargs: P.kwargs) -> T: ...
    @overload
    @classmethod
    def new(cls: Callable[P, Any], *args: P.args, **kwargs: P.kwargs) -> xr.Dataset: ...
    @classmethod
    def new(cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Create an Xarray Dataset from the Xarray specifications.

        ``DatasetSpecs.new(*args, **kwargs)`` is equivalent to
        ``asdataset(DatasetSpecs(*args, **kwargs))``,
        where ``DatasetSpecs`` is a class that inherits this class.

        Args:
            *args: Positional arguments to create an instance of the class.
            **kwargs: Keyword arguments to create an instance of the class.

        Returns:
            Xarray Dataset created from the instance.
        """
        return asdataset(cls(*args, **kwargs))


class AsDataTree:
    """Mixin class for Xarray DataTree specifications.

    It adds the ``new`` class method that creates an Xarray DataTree
    to a class with Xarray specifications (e.g., dataclass).
    """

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
        """Create an Xarray DataTree from the Xarray specifications.

        ``DataTreeSpecs.new(*args, **kwargs)`` is equivalent to
        ``asdatatree(DataTreeSpecs(*args, **kwargs))``,
        where ``DataTreeSpecs`` is a class that inherits this class.

        Args:
            *args: Positional arguments to create an instance of the class.
            **kwargs: Keyword arguments to create an instance of the class.

        Returns:
            Xarray DataTree created from the instance.
        """
        return asdatatree(cls(*args, **kwargs))


@overload
def asdataarray(obj: HasFactory[T], /) -> T: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def asdataarray(obj: Any, /) -> xr.DataArray: ...
def asdataarray(obj: Any, /) -> Any:
    """Convert given object to an Xarray DataArray.

    ``asdataarray(DataArraySpecs(*args, **kwargs))`` is equivalent to
    ``DataArraySpecs.new(*args, **kwargs)``,
    where ``DataArraySpecs`` is a class that inherits ``AsDataArray``.

    Args:
        obj: Object with Xarray specifications (e.g., dataclass instance).

    Returns:
        Xarray DataArray created from the object.
        If the object has a factory, it is used to create the DataArray.

    Raises:
        TypeError: Raised if a coordinate is given as a DataArray
            or its dims are not specified, unless it is used as is.
    """
    return to_dataarray(to_specframe(obj))


@overload
def asdataset(obj: HasFactory[T], /) -> T: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def asdataset(obj: Any, /) -> xr.Dataset: ...
def asdataset(obj: Any, /) -> Any:
    """Convert given object to an Xarray Dataset.

    ``asdataset(DatasetSpecs(*args, **kwargs))`` is equivalent to
    ``DatasetSpecs.new(*args, **kwargs)``,
    where ``DatasetSpecs`` is a class that inherits ``AsDataset``.

    Args:
        obj: Object with Xarray specifications (e.g., dataclass instance).

    Returns:
        Xarray Dataset created from the object.
        If the object has a factory, it is used to create the Dataset.

    Raises:
        TypeError: Raised if a data variable or coordinate is given as a DataArray
            or its dims are not specified, unless it is used as is.
    """
    return to_dataset(to_specframe(obj))


@overload
def asdatatree(obj: HasFactory[T], /) -> T: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def asdatatree(obj: Any, /) -> xr.DataTree: ...
def asdatatree(obj: Any, /) -> Any:
    """Convert given object to an Xarray DataTree.

    ``asdatatree(DataTreeSpecs(*args, **kwargs))`` is equivalent to
    ``DataTreeSpecs.new(*args, **kwargs)``,
    where ``DataTreeSpecs`` is a class that inherits ``AsDataTree``.

    Args:
        obj: Object with Xarray specifications (e.g., dataclass instance).

    Returns:
        Xarray DataTree created from the object.
        If the object has a factory, it is used to create the DataTree.

    Raises:
        TypeError: Raised if a data variable or coordinate is given as a DataArray
            or its dims are not specified, unless it is used as is.
        ValueError: Raised if data to be used as a node is specified
            together with any other use for the same node.
    """
    return to_datatree(to_specframe(obj))


def asis(asis: bool | None = None, /) -> ts.Spec:
    """Return a type specification for using data as is.

    Args:
        asis: Whether to give data to Xarray as is.
            If it is ``True``, dims, dtype, attrs, encoding, and broadcast
            are ignored, and those of the data (e.g., DataArray) are used.
            If it is ``False`` or ``None``, the data is given to Xarray
            together with the specified dims, attrs, and encoding.

    Returns:
        Type specification for using a data variable or coordinate as is.
    """
    return ts.Spec(xarrayspecs_asis=asis)


@overload
def attrs(**kwargs: Any) -> ts.Spec: ...
@overload
def attrs(mapping: Mapping[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
@overload
def attrs(iterable: Items[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
def attrs(*args: Any, **kwargs: Any) -> ts.Spec:
    """Return a type specification for Xarray attributes.

    Args:
        *args: Mapping or iterable of key-value pairs of the attributes.
        **kwargs: Attributes as keyword arguments.

    Returns:
        Type specification for the attributes of a data variable or coordinate.
    """
    return ts.Spec(xarrayspecs_attrs=ReadonlyDict(*args, **kwargs))


def broadcast(broadcast: bool | None = None, /) -> ts.Spec:
    """Return a type specification for broadcasting data.

    Args:
        broadcast: Whether to broadcast data to the specified dims.
            If it is ``True``, data whose number of dims is different from
            that of the specified ones (e.g., a scalar) is broadcast to them.
            Their sizes are those of the Xarray object (or the node of DataTree)
            created without such data. As in NumPy, dims of the data correspond
            to the last ones of the specified dims. A DataArray is not broadcast.
            If it is ``False`` or ``None``, or if any of the sizes is unknown,
            the data is given to Xarray without being broadcast,
            which is generally an error.

    Returns:
        Type specification for broadcasting a data variable or coordinate.
    """
    return ts.Spec(xarrayspecs_broadcast=broadcast)


@overload
def dims() -> ts.Spec: ...
@overload
def dims(iterable: Iterable[Hashable], /) -> ts.Spec: ...
@overload
def dims(*hashable: Hashable) -> ts.Spec: ...
def dims(*args: Any) -> ts.Spec:
    """Return a type specification for Xarray dimensions.

    Args:
        *args: Dimensions (e.g., ``dims("x", "y")``)
            or a single iterable of them (e.g., ``dims(("x", "y"))``).
            A single string is a dimension, not an iterable of characters.
            No arguments mean no dimensions (i.e., scalar).

    Returns:
        Type specification for the dimensions of a data variable or coordinate.
    """
    if len(args) == 1:
        return ts.Spec(xarrayspecs_dims=args[0])
    else:
        return ts.Spec(xarrayspecs_dims=args)


def dtype(dtype: Any | None = None, /) -> ts.Spec:
    """Return a type specification for Xarray data type.

    Args:
        dtype: Data type that data is converted to.
            If it is ``None`` or ``Any``, the data is not converted.

    Returns:
        Type specification for the data type of a data variable or coordinate.
    """
    return ts.Spec(xarrayspecs_dtype=dtype)


@overload
def encoding(**kwargs: Any) -> ts.Spec: ...
@overload
def encoding(mapping: Mapping[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
@overload
def encoding(iterable: Items[Hashable, Any], /, **kwargs: Any) -> ts.Spec: ...
def encoding(*args: Any, **kwargs: Any) -> ts.Spec:
    """Return a type specification for Xarray encoding.

    Args:
        *args: Mapping or iterable of key-value pairs of the encoding.
        **kwargs: Encoding as keyword arguments.

    Returns:
        Type specification for the encoding of a data variable or coordinate.
    """
    return ts.Spec(xarrayspecs_encoding=ReadonlyDict(*args, **kwargs))


def name(name: Hashable | None = None, /) -> ts.Spec:
    """Return a type specification for Xarray name.

    Args:
        name: Name of a data variable, coordinate, or attribute.
            If it is ``None``, the name of the annotation is used.

    Returns:
        Type specification for the name.
    """
    return ts.Spec(xarrayspecs_name=name)


def node(node: str | None = None, /) -> ts.Spec:
    """Return a type specification for Xarray node.

    Args:
        node: Path of the node in an Xarray DataTree (e.g., ``"/child"``).
            If it is ``None``, the data is not included in any node.
            Factory, name, and encoding without a node are used for the DataTree
            itself, while those with a node (including the root node ``"/"``)
            are used for the Dataset of the node.

    Returns:
        Type specification for the node.
    """
    return ts.Spec(xarrayspecs_node=node)


def use(use: Use | None = None, /) -> ts.Spec:
    """Return a type specification for Xarray use.

    Args:
        use: How data is used in an Xarray object. One of the following:

            - ``"attr"``: Single attribute.
            - ``"attrs"``: Mapping of names to attributes.
            - ``"coord"``: Single coordinate.
            - ``"coords"``: Mapping of names to coordinates.
            - ``"data"``: Single data variable.
            - ``"data_vars"``: Mapping of names to data variables.
            - ``"encoding"``: Encoding of the Xarray object.
            - ``"factory"``: Function (or class) to create the Xarray object.
            - ``"name"``: Name of the Xarray object (not used for Dataset).
            - ``"node"``: Dataset or DataTree as a node of DataTree
              (only used for DataTree). It defines the whole node, and thus cannot
              be specified together with any other use for the same node.
              Its dims, dtype, attrs, and encoding are ignored.

            If it is ``None``, the data is ignored.

            If the same thing is specified more than once (e.g., data variables
            with the same name in the same node, or factories of the same object),
            the last one in the order of fields is used. A field redefined
            in a subclass keeps its position in the parent class.

    Returns:
        Type specification for the use.
    """
    return ts.Spec(xarrayspecs_use=use)
