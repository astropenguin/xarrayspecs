"""Conversion of objects with Xarray specifications to Xarray objects."""

__all__ = ["to_dataarray", "to_dataset", "to_datatree", "to_specframe"]

# standard library
from collections.abc import Callable, Hashable, Iterable, Mapping, Reversible
from enum import Enum
from typing import Any, NamedTuple, TypeVar, cast, get_args, get_origin

# dependencies
import numpy as np
import pandas as pd
import typespecs as ts
import xarray as xr
from pandas.api.types import is_scalar
from typespecs.typing import is_literal

# type hints
T = TypeVar("T")


class VarDef(NamedTuple):
    """Xarray variable definition.

    Xarray accepts it in the same way as a tuple of dims, data, attrs, and encoding,
    while it can be distinguished from a tuple given as data.
    """

    dims: tuple[Hashable, ...] | None
    """Dimensions of the variable (``None`` if not specified)."""

    data: Any
    """Data of the variable."""

    attrs: dict[Hashable, Any] | None
    """Attributes of the variable (``None`` if not specified)."""

    encoding: dict[Hashable, Any] | None
    """Encoding of the variable (``None`` if not specified)."""


class ScalarDef(VarDef):
    """Xarray variable definition whose scalar data is to be broadcast to its dims."""


class Use(str, Enum):
    """Xarray uses, which define how data is used in an Xarray object."""

    ATTR = "attr"
    """Single attribute."""

    ATTRS = "attrs"
    """Mapping of names to attributes."""

    COORD = "coord"
    """Single coordinate."""

    COORDS = "coords"
    """Mapping of names to coordinates."""

    DATA = "data"
    """Single data variable."""

    DATA_VARS = "data_vars"
    """Mapping of names to data variables."""

    ENCODING = "encoding"
    """Encoding of the Xarray object."""

    FACTORY = "factory"
    """Function (or class) to create the Xarray object."""

    NAME = "name"
    """Name of the Xarray object (not used for Dataset)."""

    NODE = "node"
    """Dataset or DataTree as a node of DataTree (only used for DataTree)."""


def to_dataarray(specs: pd.DataFrame, /) -> xr.DataArray:
    """Convert given specification DataFrame to an Xarray DataArray.

    Args:
        specs: Specification DataFrame created by ``to_specframe``.
            If it has multiple data variables, only the last one is used.

    Returns:
        Xarray DataArray created from the specification DataFrame.
        If no coordinates are specified, those of the data are used, if any.

    Raises:
        TypeError: Raised if a coordinate is given as a DataArray
            although any of its dims, attrs, and encoding is specified.
        ValueError: Raised if a scalar cannot be broadcast
            because the size of any of its dims is unknown.
    """
    DataArray = last(find(specs, Use.FACTORY).values(), xr.DataArray)
    coords = find(specs, Use.COORD, Use.COORDS, converter=to_var_like)
    data_vars = find(specs, Use.DATA, Use.DATA_VARS, converter=to_var_like)

    data_vars = dict([last(data_vars.items(), (None, None))])
    coords, data_vars = broadcast_scalars(coords, data_vars, get_dataarray_sizes)
    name, data_var = last(data_vars.items(), (None, None))

    if isinstance(data_var, VarDef):
        dims, data, attrs, encoding = data_var
    else:
        dims, data, attrs, encoding = (None, data_var, None, None)

    encoding = last(find(specs, Use.ENCODING).values(), encoding)

    da = DataArray(data, coords or None, dims, name, attrs)
    da.attrs.update(find(specs, Use.ATTR, Use.ATTRS))
    da.encoding.update(encoding or {})
    da.name = last(find(specs, Use.NAME).values(), da.name)
    return da


def to_dataset(specs: pd.DataFrame, /) -> xr.Dataset:
    """Convert given specification DataFrame to an Xarray Dataset.

    Args:
        specs: Specification DataFrame created by ``to_specframe``.

    Returns:
        Xarray Dataset created from the specification DataFrame.

    Raises:
        TypeError: Raised if a data variable or coordinate is given as a DataArray
            although any of its dims, attrs, and encoding is specified.
        ValueError: Raised if a scalar cannot be broadcast
            because the size of any of its dims is unknown.
    """
    Dataset = last(find(specs, Use.FACTORY).values(), xr.Dataset)
    coords = find(specs, Use.COORD, Use.COORDS, converter=to_var_like)
    data_vars = find(specs, Use.DATA, Use.DATA_VARS, converter=to_var_like)
    coords, data_vars = broadcast_scalars(coords, data_vars, get_dataset_sizes)
    encoding = last(find(specs, Use.ENCODING).values(), None)

    ds = Dataset(data_vars or None, coords or None)
    ds.attrs.update(find(specs, Use.ATTR, Use.ATTRS))
    ds.encoding.update(encoding or {})
    return ds


def to_datatree(specs: pd.DataFrame, /) -> xr.DataTree:
    """Convert given specification DataFrame to an Xarray DataTree.

    Args:
        specs: Specification DataFrame created by ``to_specframe``.
            Rows with the same node are converted to the node by ``to_node``.
            Rows without a node are not included in any node, but factory, name,
            and encoding in them are used for the DataTree itself.

    Returns:
        Xarray DataTree created from the specification DataFrame.
        Encoding without a node is added to that of the root node,
        and has priority over it.

    Raises:
        TypeError: Raised if a data variable or coordinate is given as a DataArray
            although any of its dims, attrs, and encoding is specified.
        ValueError: Raised if data to be used as a node is specified
            together with any other use for the same node,
            or any of its dims, dtype, attrs, and encoding is specified.
            It is also raised if a scalar cannot be broadcast
            because the size of any of its dims is unknown.
    """
    tree_specs = specs[specs.xarrayspecs_node.isna()]
    DataTree = last(find(tree_specs, Use.FACTORY).values(), xr.DataTree)
    encoding = last(find(tree_specs, Use.ENCODING).values(), None)
    nodes: dict[str, xr.Dataset | Any] = {}

    for path, node_specs in specs.groupby("xarrayspecs_node", dropna=True):
        nodes[path] = to_node(node_specs)  # type: ignore

    dt = DataTree.from_dict(nodes)
    dt.encoding.update(encoding or {})
    dt.name = last(find(tree_specs, Use.NAME).values(), dt.name)
    return dt


def to_node(specs: pd.DataFrame, /) -> xr.Dataset | Any:
    """Convert given specification DataFrame to a node of an Xarray DataTree.

    Args:
        specs: Specification DataFrame whose rows have the same node.

    Returns:
        Data to be used as the node (e.g., Dataset or DataTree) as is, if given.
        If multiple ones are given, the last one is used. Its type is not checked.
        Xarray Dataset created by ``to_dataset`` otherwise.

    Raises:
        TypeError: Raised if a data variable or coordinate is given as a DataArray
            although any of its dims, attrs, and encoding is specified.
        ValueError: Raised if data to be used as a node is specified
            together with any other use for the same node,
            or any of its dims, dtype, attrs, and encoding is specified.
            It is also raised if a scalar cannot be broadcast
            because the size of any of its dims is unknown.
    """
    is_node = specs.xarrayspecs_use.dropna() == Use.NODE

    if not is_node.any():
        return to_dataset(specs)

    if not is_node.all():
        raise ValueError(
            f"Use of {Use.NODE.value!r} cannot be specified "
            "together with other uses for the same node "
            f"{specs.xarrayspecs_node.iloc[0]!r}."
        )

    nodes = find(specs, Use.NODE, converter=to_node_like)
    return last(nodes.values(), None)


def to_specframe(obj: Any, /) -> pd.DataFrame:
    """Convert given object to a specification DataFrame.

    Args:
        obj: Object with Xarray specifications (e.g., dataclass instance).

    Returns:
        Specification DataFrame, where each row has the data
        and Xarray specifications of an annotation in the object.
        The name is filled with the index of the row if it is not specified.
    """
    specs = ts.from_annotated(
        obj,
        conflict={
            "xarrayspecs_attrs": "update",
            "xarrayspecs_encoding": "update",
        },
        default={
            "xarrayspecs_attrs": None,
            "xarrayspecs_broadcast": None,
            "xarrayspecs_dims": None,
            "xarrayspecs_dtype": None,
            "xarrayspecs_encoding": None,
            "xarrayspecs_name": None,
            "xarrayspecs_node": None,
            "xarrayspecs_use": None,
        },
    )
    index = specs.index.to_series()
    return specs.assign(xarrayspecs_name=specs.xarrayspecs_name.fillna(index))


def broadcast_scalars(
    coords: dict[Hashable, Any],
    data_vars: dict[Hashable, Any],
    get_sizes: Callable[
        [dict[Hashable, Any], dict[Hashable, Any]],
        Mapping[Hashable, int],
    ],
    /,
) -> tuple[dict[Hashable, Any], dict[Hashable, Any]]:
    """Broadcast scalars in given coordinates and data variables to their dims.

    Args:
        coords: Dictionary of names to coordinates created by ``to_var_like``.
        data_vars: Dictionary of names to data variables created by ``to_var_like``.
        get_sizes: Function that takes the coordinates and data variables
            except ``ScalarDef``, and returns the sizes of the Xarray object
            created from them. It is only called if there is any ``ScalarDef``.

    Returns:
        Coordinates and data variables, where each ``ScalarDef`` is replaced
        by ``VarDef`` with an array filled with the scalar. Others are not changed.

    Raises:
        ValueError: Raised if the size of any dim of a scalar is unknown.
    """

    def drop(variables: dict[Hashable, Any], /) -> dict[Hashable, Any]:
        return {
            name: var
            for name, var in variables.items()
            if not isinstance(var, ScalarDef)
        }

    def fill(variables: dict[Hashable, Any], /) -> dict[Hashable, Any]:
        filled = variables.copy()

        for name, var in variables.items():
            if not isinstance(var, ScalarDef):
                continue

            dims = var.dims or ()

            if unknown := [dim for dim in dims if dim not in sizes]:
                raise ValueError(
                    f"Scalar of {name!r} cannot be broadcast "
                    f"because sizes of dims {unknown!r} are unknown."
                )

            data = np.full([sizes[dim] for dim in dims], var.data)
            filled[name] = VarDef(dims, data, var.attrs, var.encoding)

        return filled

    fixed_coords, fixed_data_vars = drop(coords), drop(data_vars)

    if len(fixed_coords) == len(coords) and len(fixed_data_vars) == len(data_vars):
        return coords, data_vars

    sizes = get_sizes(fixed_coords, fixed_data_vars)
    return fill(coords), fill(data_vars)


def get_dataarray_sizes(
    coords: dict[Hashable, Any],
    data_vars: dict[Hashable, Any],
    /,
) -> Mapping[Hashable, int]:
    """Return the sizes of a DataArray created from given variables.

    Args:
        coords: Dictionary of names to coordinates created by ``to_var_like``.
        data_vars: Dictionary of a name to the data variable created by
            ``to_var_like``. It is empty if the data is a scalar to be broadcast.

    Returns:
        Sizes of the data, which the coordinates must match,
        because a DataArray does not align them with the data.
        Sizes of the coordinates if the data is a scalar to be broadcast.
    """
    for var in data_vars.values():
        if isinstance(var, VarDef):
            return xr.DataArray(var.data, dims=var.dims).sizes
        else:
            return xr.DataArray(var).sizes

    sizes: dict[Hashable, int] = {}

    # get them one by one because a Dataset aligns the coordinates with each other
    for name, var in coords.items():
        sizes.update(xr.Dataset(coords={name: var}).sizes)

    return sizes


def get_dataset_sizes(
    coords: dict[Hashable, Any],
    data_vars: dict[Hashable, Any],
    /,
) -> Mapping[Hashable, int]:
    """Return the sizes of a Dataset created from given variables.

    Args:
        coords: Dictionary of names to coordinates created by ``to_var_like``.
        data_vars: Dictionary of names to data variables created by ``to_var_like``.

    Returns:
        Sizes of the Dataset. They may be different from those of each variable,
        because a Dataset aligns DataArrays by their indexes.
    """
    return xr.Dataset(data_vars, coords).sizes


def as_is(data: Any, spec: Any, /) -> Any:
    """Return given data as is.

    Args:
        data: Data to be returned.
        spec: Row of the specification DataFrame for the data (not used).

    Returns:
        The same object as the data.
    """
    return data


def find(
    specs: pd.DataFrame,
    use_scalar: Use,
    use_mapping: Use | None = None,
    /,
    *,
    converter: Callable[[Any, Any], T] = as_is,
) -> dict[Hashable, T]:
    """Find data with given Xarray use(s) in given specification DataFrame.

    Rows without Xarray use (i.e., ``None``) are ignored.

    Args:
        specs: Specification DataFrame to search.
        use_scalar: Xarray use of rows that have single data.
        use_mapping: Xarray use of rows that have a mapping of names to data.
            If it is ``None``, no such rows are searched for.
            Rows whose mapping is ``None`` are ignored.
        converter: Function that takes data and the specification row
            and returns converted data. By default, the data is returned as is.

    Returns:
        Dictionary of names to (converted) data.
        If a name is duplicated, the last data is used at the last position.
    """
    items: dict[Hashable, T] = {}

    for spec in cast(Iterable[Any], specs.itertuples()):
        if (use := spec.xarrayspecs_use) is None:
            continue

        if use == use_scalar:
            name = spec.xarrayspecs_name
            items.pop(name, None)  # to move the name to the end
            items[name] = converter(spec.data, spec)
        elif use == use_mapping and spec.data is not None:
            for name, data in spec.data.items():
                items.pop(name, None)  # to move the name to the end
                items[name] = converter(data, spec)

    return items


def last(obj: Reversible[T], default: T, /) -> T:
    """Return the last element of given reversible object.

    Args:
        obj: Reversible object to get the last element from.
        default: Default value for when the object is empty.

    Returns:
        Last element if the object is not empty. Default value otherwise.
    """
    return next(reversed(obj), default)


def is_unambiguous(spec: Any, /, *, include_dtype: bool = False) -> bool:
    """Check if data can be used as is with given specification row.

    Args:
        spec: Row of the specification DataFrame for the data.
        include_dtype: Whether to check dtype as well.

    Returns:
        ``True`` if none of dims, attrs, and encoding (and dtype
        if ``include_dtype`` is ``True``) is specified, which means
        that they do not conflict with those of the data (e.g., DataArray).
        ``False`` otherwise.
    """
    return (
        spec.xarrayspecs_dims is None
        and spec.xarrayspecs_attrs is None
        and spec.xarrayspecs_encoding is None
        and (not include_dtype or spec.xarrayspecs_dtype is None)
    )


def to_node_like(data: Any, spec: Any, /) -> Any:
    """Convert given data and specification row to an Xarray node-like object.

    Args:
        data: Data of the node.
        spec: Row of the specification DataFrame for the node.

    Returns:
        Data of the node as is. Its type is not checked.

    Raises:
        ValueError: Raised if any of dims, dtype, attrs, and encoding is specified,
            because they are only for variables.
    """
    if is_unambiguous(spec, include_dtype=True):
        return data
    else:
        raise ValueError(
            "Dims, dtype, attrs, and encoding cannot be specified "
            f"for data to be used as node {spec.xarrayspecs_node!r}."
        )


def to_var_like(data: Any, spec: Any, /) -> VarDef | Any:
    """Convert given data and specification row to an Xarray variable-like object.

    Args:
        data: Data of the variable.
        spec: Row of the specification DataFrame for the variable.

    Returns:
        Data of the variable (converted to the specified dtype, if any)
        if none of dims, attrs, and encoding is specified,
        which lets Xarray infer them from the data (e.g., DataArray).
        Xarray variable definition with the converted data otherwise.
        If the data is a scalar to be broadcast, it is ``ScalarDef``.
    """
    # check before the dtype conversion, which makes a scalar a 0-d array
    to_broadcast = spec.xarrayspecs_broadcast and is_scalar(data)

    if (dims := spec.xarrayspecs_dims) is not None:
        if is_literal(dims) or is_scalar(dims):
            dims = (dims,)

        if get_origin(dims) is tuple:
            dims = get_args(dims)

        dims = tuple(get_args(v)[0] if is_literal(v) else v for v in dims)

    if (dtype := spec.xarrayspecs_dtype) is not Any and dtype is not None:
        if is_literal(dtype):
            dtype = get_args(dtype)[0]

        if hasattr(data, "astype"):
            data = data.astype(dtype, copy=False)
        else:
            data = np.asarray(data, dtype=dtype)

    if is_unambiguous(spec):
        return data

    args = (dims, data, spec.xarrayspecs_attrs, spec.xarrayspecs_encoding)

    if dims and to_broadcast:
        return ScalarDef(*args)
    else:
        return VarDef(*args)
