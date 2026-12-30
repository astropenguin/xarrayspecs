"""Conversion of objects with Xarray specifications to Xarray objects."""

__all__ = ["to_dataarray", "to_dataset", "to_datatree", "to_specframe"]

# standard library
from collections.abc import Callable, Hashable, Iterable, Reversible
from enum import Enum
from typing import Any, TypeVar, cast, get_args, get_origin

# dependencies
import numpy as np
import pandas as pd
import typespecs as ts
import xarray as xr
from pandas.api.types import is_scalar
from typespecs.typing import is_literal

# type hints
T = TypeVar("T")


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
    """
    DataArray = find_last(specs, Use.FACTORY, default=xr.DataArray)
    coords = find(specs, Use.COORD, Use.COORDS, converter=to_var_like)
    data_vars = find(specs, Use.DATA, Use.DATA_VARS, converter=to_var_def)

    name, (dims, data, attrs, encoding) = last(
        data_vars.items(),
        (None, (None, None, None, None)),
    )

    da = DataArray(data, coords or None, dims, name, attrs)
    da.attrs.update(find(specs, Use.ATTR, Use.ATTRS))
    da.encoding.update(find_last(specs, Use.ENCODING, default=encoding) or {})
    da.name = find_last(specs, Use.NAME, default=da.name)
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
    """
    Dataset = find_last(specs, Use.FACTORY, default=xr.Dataset)
    coords = find(specs, Use.COORD, Use.COORDS, converter=to_var_like)
    data_vars = find(specs, Use.DATA, Use.DATA_VARS, converter=to_var_like)

    ds = Dataset(data_vars or None, coords or None)
    ds.attrs.update(find(specs, Use.ATTR, Use.ATTRS))
    ds.encoding.update(find_last(specs, Use.ENCODING) or {})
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
            although any of its dims, attrs, and encoding is specified,
            or if data to be used as a node is not a Dataset or DataTree,
            or any of its dims, dtype, attrs, and encoding is specified.
        ValueError: Raised if data to be used as a node is specified
            together with any other use for the same node.
    """
    tree_specs = specs[specs["xarrayspecs_node"].isna()]
    DataTree = find_last(tree_specs, Use.FACTORY, default=xr.DataTree)
    nodes: dict[str, xr.Dataset | xr.DataTree] = {}

    for path, node_specs in specs.groupby("xarrayspecs_node", dropna=True):
        nodes[path] = to_node(node_specs)  # type: ignore

    dt = DataTree.from_dict(nodes)
    dt.encoding.update(find_last(tree_specs, Use.ENCODING) or {})
    dt.name = find_last(tree_specs, Use.NAME, default=dt.name)
    return dt


def to_node(specs: pd.DataFrame, /) -> xr.Dataset | xr.DataTree:
    """Convert given specification DataFrame to a node of an Xarray DataTree.

    Args:
        specs: Specification DataFrame whose rows have the same node.

    Returns:
        Dataset or DataTree if it is given as the node.
        If multiple ones are given, the last one is used.
        Xarray Dataset created by ``to_dataset`` otherwise.

    Raises:
        TypeError: Raised if a data variable or coordinate is given as a DataArray
            although any of its dims, attrs, and encoding is specified,
            or if data to be used as a node is not a Dataset or DataTree,
            or any of its dims, dtype, attrs, and encoding is specified.
        ValueError: Raised if data to be used as a node is specified
            together with any other use for the same node.
    """
    is_node = specs["xarrayspecs_use"].dropna() == Use.NODE

    if not is_node.any():
        return to_dataset(specs)

    if not is_node.all():
        path = specs["xarrayspecs_node"].iloc[0]
        raise ValueError(
            f"Use of {Use.NODE.value!r} cannot be specified "
            f"together with other uses for the same node {path!r}."
        )

    return find_last(specs, Use.NODE, converter=to_node_like)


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
            "xarrayspecs_dims": None,
            "xarrayspecs_dtype": None,
            "xarrayspecs_encoding": None,
            "xarrayspecs_name": None,
            "xarrayspecs_node": None,
            "xarrayspecs_use": None,
        },
    )
    index = specs.index.to_series()
    specs["xarrayspecs_name"] = specs["xarrayspecs_name"].fillna(index)
    return specs


def find(
    specs: pd.DataFrame,
    use_scalar: Use,
    use_mapping: Use | None = None,
    /,
    *,
    converter: Callable[[Any, Any], T] | None = None,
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
            and returns converted data. If it is ``None``, the data is returned as is.

    Returns:
        Dictionary of names to (converted) data.
        If a name is duplicated, the last data is used.
    """
    if converter is None:

        def converter(data: Any, spec: Any, /) -> Any:
            return data

    items: dict[Hashable, T] = {}

    for spec in cast(Iterable[Any], specs.itertuples()):
        if (use := spec.xarrayspecs_use) is None:
            continue

        if use == use_scalar:
            items[spec.xarrayspecs_name] = converter(spec.data, spec)
        elif use == use_mapping and spec.data is not None:
            for name, data in spec.data.items():
                items[name] = converter(data, spec)

    return items


def find_last(
    specs: pd.DataFrame,
    use_scalar: Use,
    use_mapping: Use | None = None,
    /,
    *,
    converter: Callable[[Any, Any], Any] | None = None,
    default: Any = None,
) -> Any:
    """Find the last data with given Xarray use(s) in given specification DataFrame.

    Args:
        specs: Specification DataFrame to search.
        use_scalar: Xarray use of rows that have single data.
        use_mapping: Xarray use of rows that have a mapping of names to data.
            See ``find`` for details.
        converter: Function that takes data and the specification row
            and returns converted data. If it is ``None``, the data is returned as is.
        default: Default value for when no data is found.

    Returns:
        Last (converted) data if found (even if it is ``None``).
        Default value otherwise.
    """
    items = find(specs, use_scalar, use_mapping, converter=converter)
    return last(items.values(), default)


def last(obj: Reversible[T], default: T, /) -> T:
    """Return the last element of given reversible object.

    Args:
        obj: Reversible object to get the last element from.
        default: Default value for when the object is empty.

    Returns:
        Last element if the object is not empty. Default value otherwise.
    """
    return next(reversed(obj), default)


def to_node_like(data: Any, spec: Any, /) -> xr.Dataset | xr.DataTree:
    """Convert given data and specification row to an Xarray node-like object.

    Args:
        data: Data of the node.
        spec: Row of the specification DataFrame for the node.

    Returns:
        Data of the node as is.

    Raises:
        TypeError: Raised if the data is not a Dataset or DataTree,
            or any of dims, dtype, attrs, and encoding is specified,
            because they are only for variables.
    """
    path = spec.xarrayspecs_node

    if not isinstance(data, (xr.Dataset, xr.DataTree)):
        raise TypeError(
            f"Data to be used as node {path!r} must be a Dataset or DataTree "
            f"(got {type(data).__name__})."
        )

    if not (
        spec.xarrayspecs_dims is None
        and spec.xarrayspecs_dtype is None
        and spec.xarrayspecs_attrs is None
        and spec.xarrayspecs_encoding is None
    ):
        raise TypeError(
            "Dims, dtype, attrs, and encoding cannot be specified "
            f"for data to be used as node {path!r}."
        )

    return data


def to_var_def(
    data: Any,
    spec: Any,
    /,
) -> tuple[
    tuple[Hashable, ...] | None,  # dims
    Any,  # data
    dict[Hashable, Any] | None,  # attrs
    dict[Hashable, Any] | None,  # encoding
]:
    """Convert given data and specification row to an Xarray variable definition.

    Args:
        data: Data of the variable.
        spec: Row of the specification DataFrame for the variable.

    Returns:
        Tuple of dims, data, attrs, and encoding of the variable.
        The data is converted to the specified dtype, if any.
        Each of dims, attrs, and encoding is ``None`` if it is not specified.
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

    return dims, data, spec.xarrayspecs_attrs, spec.xarrayspecs_encoding


def to_var_like(data: Any, spec: Any, /) -> Any:
    """Convert given data and specification row to an Xarray variable-like object.

    Unlike ``to_var_def``, it lets Xarray infer dims, attrs, and encoding
    from the data (e.g., DataArray) if none of them is specified.

    Args:
        data: Data of the variable.
        spec: Row of the specification DataFrame for the variable.

    Returns:
        Data of the variable (converted to the specified dtype, if any)
        if none of dims, attrs, and encoding is specified.
        Xarray variable definition otherwise.
    """
    var_def = dims, data, attrs, encoding = to_var_def(data, spec)

    if dims is None and attrs is None and encoding is None:
        return data
    else:
        return var_def
