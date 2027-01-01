"""Conversion of objects with Xarray specifications to Xarray objects."""

__all__ = ["to_dataarray", "to_dataset", "to_datatree", "to_specframe"]

# standard library
from collections.abc import Callable, Hashable, Iterable, Mapping, Reversible
from enum import Enum
from functools import partial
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
            or its dims are not specified, unless it is used as is.
    """
    DataArray = last(find(specs, Use.FACTORY).values(), xr.DataArray)
    coords, data_vars = to_vars(specs)

    if specs.xarrayspecs_broadcast.any():
        fixed = drop_none(coords)
        data_var = last(data_vars.values(), None)
        sizes: Mapping[Any, int]

        if data_var is None:
            sizes = xr.Dataset(coords=fixed).sizes
        elif isinstance(data_var, VarDef):
            sizes = xr.DataArray(data_var.data, fixed or None, data_var.dims).sizes
        else:
            sizes = xr.DataArray(data_var, fixed or None).sizes

        coords, data_vars = to_vars(specs, sizes=sizes)

    name, data_var = last(data_vars.items(), (None, None))

    if isinstance(data_var, VarDef):
        dims, data, attrs, encoding = data_var
        encoding = encoding or {}
    else:
        dims, data, attrs, encoding = None, data_var, None, {}

    da = DataArray(data, coords or None, dims, name, attrs)
    da.attrs.update(find(specs, Use.ATTR, Use.ATTRS))
    da.encoding.update(last(find(specs, Use.ENCODING).values(), encoding) or {})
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
            or its dims are not specified, unless it is used as is.
    """
    Dataset = last(find(specs, Use.FACTORY).values(), xr.Dataset)
    coords, data_vars = to_vars(specs)

    if specs.xarrayspecs_broadcast.any():
        sizes = xr.Dataset(drop_none(data_vars), drop_none(coords)).sizes
        coords, data_vars = to_vars(specs, sizes=sizes)

    ds = Dataset(data_vars or None, coords or None)
    ds.attrs.update(find(specs, Use.ATTR, Use.ATTRS))
    ds.encoding.update(last(find(specs, Use.ENCODING).values(), {}) or {})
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
            or its dims are not specified, unless it is used as is.
        ValueError: Raised if data to be used as a node is specified
            together with any other use for the same node.
    """
    tree_specs = specs[specs.xarrayspecs_node.isna()]
    DataTree = last(find(tree_specs, Use.FACTORY).values(), xr.DataTree)
    nodes: dict[str, Any] = {}

    for path, node_specs in specs.groupby("xarrayspecs_node", dropna=True):
        nodes[path] = to_node(node_specs)  # type: ignore

    dt = DataTree.from_dict(nodes)
    dt.encoding.update(last(find(tree_specs, Use.ENCODING).values(), {}) or {})
    dt.name = last(find(tree_specs, Use.NAME).values(), dt.name)
    return dt


def to_node(specs: pd.DataFrame, /) -> Any:
    """Convert given specification DataFrame to a node of an Xarray DataTree.

    Args:
        specs: Specification DataFrame whose rows have the same node.

    Returns:
        Data to be used as the node (e.g., Dataset or DataTree) as is, if given.
        If multiple ones are given, the last one is used. Its type is not checked.
        Xarray Dataset created by ``to_dataset`` otherwise.

    Raises:
        TypeError: Raised if a data variable or coordinate is given as a DataArray
            or its dims are not specified, unless it is used as is.
        ValueError: Raised if data to be used as a node is specified
            together with any other use for the same node.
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

    return last(find(specs, Use.NODE).values(), None)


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
            "xarrayspecs_asis": None,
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


def to_asis(data: Any, spec: Any, /) -> Any:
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
    converter: Callable[[Any, Any], T] = to_asis,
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


def drop_none(mapping: Mapping[Hashable, Any], /) -> dict[Hashable, Any]:
    """Drop items whose values are ``None`` from given mapping.

    Args:
        mapping: Mapping to drop the items from.

    Returns:
        Dictionary of the remaining items.
    """
    return {key: value for key, value in mapping.items() if value is not None}


def to_vars(
    specs: pd.DataFrame,
    /,
    *,
    sizes: Mapping[Any, int] | None = None,
) -> tuple[dict[Hashable, Any], dict[Hashable, Any]]:
    """Convert given specification DataFrame to Xarray variables.

    Args:
        specs: Specification DataFrame created by ``to_specframe``.
        sizes: Mapping of dims to their sizes. See ``to_var`` for details.

    Returns:
        Dictionaries of names to coordinates and data variables.
    """
    converter = partial(to_var, sizes=sizes)
    coords = find(specs, Use.COORD, Use.COORDS, converter=converter)
    data_vars = find(specs, Use.DATA, Use.DATA_VARS, converter=converter)
    return coords, data_vars


def to_var(
    data: Any,
    spec: Any,
    /,
    *,
    sizes: Mapping[Any, int] | None = None,
) -> VarDef | Any:
    """Convert given data and specification row to an Xarray variable.

    Args:
        data: Data of the variable.
        spec: Row of the specification DataFrame for the variable.
        sizes: Mapping of dims to their sizes, to which data is broadcast.
            If it is ``None``, they are regarded as not determined yet.

    Returns:
        Data of the variable as is if it is specified to be used as is.
        In this case, dims, dtype, attrs, encoding, and broadcast are ignored.
        Xarray variable definition created by ``to_vardef`` otherwise.
        If it is specified to be broadcast, and the number of dims of the data
        is different from that of the specified ones, the data is broadcast
        to the sizes, or ``None`` is returned if they are not determined yet.
    """
    if spec.xarrayspecs_asis:
        return to_asis(data, spec)

    var = to_vardef(data, spec)

    if (
        not spec.xarrayspecs_broadcast
        or var.dims is None
        or isinstance(var.data, xr.DataArray)
        or np.ndim(var.data) == len(var.dims)
    ):
        return var

    if sizes is None:
        return None

    if not all(dim in sizes for dim in var.dims):
        return var

    shape = [sizes[dim] for dim in var.dims]
    return var._replace(data=np.broadcast_to(var.data, shape).copy())


def to_vardef(data: Any, spec: Any, /) -> VarDef:
    """Convert given data and specification row to an Xarray variable definition.

    Args:
        data: Data of the variable.
        spec: Row of the specification DataFrame for the variable.

    Returns:
        Xarray variable definition with the specified dims, attrs, and encoding,
        and the data (converted to the specified dtype, if any).
    """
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

    return VarDef(dims, data, spec.xarrayspecs_attrs, spec.xarrayspecs_encoding)
