"""The STAC query extension: operators on indexed properties as index queries, every
other operator as a Python predicate on the item's properties.

Index ranges are half-open (``lo <= v < hi``) over the index's own value domain, so
each operator becomes a range bounded by two domain values next to the operand:
``ceil(v)``, the smallest value ``>= v``, and ``succ(v)``, the smallest value ``> v``.
"""

import datetime
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import icechunk as ic

from icechunk_stac._time import format_ns, parse_instant

__all__ = ["NOTHING", "OPERATORS", "Nothing", "index_leaf", "python_predicate"]

OPERATORS = ("eq", "neq", "lt", "lte", "gt", "gte", "in")


class Nothing:
    """A query matching no item (``eq`` 20.5 on an integer index, ``in`` []).

    Public as `icechunk_stac.Nothing`; `NOTHING` is its one instance. An index query
    can't express "nothing", so a `Plan` whose query is `NOTHING` must not be run.
    """

    def __repr__(self) -> str:
        return "NOTHING"


NOTHING = Nothing()

type Leaf = ic.Query | Nothing


@dataclass(frozen=True)
class Bounds:
    ceil: Any  # smallest domain value >= the operand
    succ: Any  # smallest domain value > the operand
    exact: Any  # the domain value equal to the operand, NOTHING if there is none


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _bounds(value_type: str, v: Any) -> Bounds | None:
    """The operand on the index's domain, ``None`` if the index can't express it."""
    match value_type:
        case "int64" if _is_number(v) and math.isfinite(v):
            if isinstance(v, int):
                return Bounds(v, v + 1, v)
            exact = int(v) if v.is_integer() else NOTHING
            return Bounds(math.ceil(v), math.floor(v) + 1, exact)
        case "float64" if _is_number(v) and math.isfinite(v):
            f = float(v)
            return Bounds(f, math.nextafter(f, math.inf), f)
        case "string" if isinstance(v, str):
            # bytewise order: the next string after s is s + NUL
            return Bounds(v, v + "\x00", v)
        case "timestamp" if isinstance(v, (str, datetime.datetime)):
            try:
                t = parse_instant(v)
            except ValueError:
                return None
            return Bounds(format_ns(t), format_ns(t + 1), format_ns(t))
    return None


def _or(leaves: list[Leaf]) -> Leaf:
    qs = [q for q in leaves if not isinstance(q, Nothing)]
    if not qs:
        return NOTHING
    out = qs[0]
    for q in qs[1:]:
        out = out | q
    return out


def index_leaf(index: str, value_type: str, op: str, value: Any) -> Leaf | None:
    """`op` `value` on `index` as an index query, ``None`` if the index can't express
    it (the operator is then evaluated in Python)."""
    if value_type == "bool":
        if op in ("eq", "neq") and isinstance(value, bool):
            return ic.Eq(index, value if op == "eq" else not value)
        if op == "in" and all(isinstance(v, bool) for v in value):
            return _or([ic.Eq(index, v) for v in value])
        return None
    if op == "in":
        leaves = [index_leaf(index, value_type, "eq", v) for v in value]
        if any(q is None for q in leaves):
            return None
        return _or([q for q in leaves if q is not None])
    b = _bounds(value_type, value)
    if b is None:
        return None
    match op:
        case "eq":
            return NOTHING if isinstance(b.exact, Nothing) else ic.Eq(index, b.exact)
        case "neq":
            return ic.Range(index, hi=b.ceil) | ic.Range(index, lo=b.succ)
        case "lt":
            return ic.Range(index, hi=b.ceil)
        case "lte":
            return ic.Range(index, hi=b.succ)
        case "gt":
            return ic.Range(index, lo=b.succ)
        case "gte":
            return ic.Range(index, lo=b.ceil)
    raise ValueError(f"unknown query operator {op!r}")


def _comparable(a: Any, b: Any) -> bool:
    return (
        (isinstance(a, bool) and isinstance(b, bool))
        or (_is_number(a) and _is_number(b))
        or (isinstance(a, str) and isinstance(b, str))
    )


def python_predicate(
    name: str, op: str, value: Any
) -> Callable[[Mapping[str, Any]], bool]:
    """`op` `value` on property `name` as a predicate on an item's properties.

    A missing property, or one of another type than the operand (numbers, strings and
    booleans don't compare with each other), matches no operator, ``neq`` included,
    as with an index, which holds no entry for such an item.
    """
    sentinel = object()

    def compare(x: Any) -> bool:
        if op == "in":
            return any(_comparable(x, v) and x == v for v in value)
        if not _comparable(x, value):
            return False
        match op:
            case "eq":
                return bool(x == value)
            case "neq":
                return bool(x != value)
            case "lt":
                return bool(x < value)
            case "lte":
                return bool(x <= value)
            case "gt":
                return bool(x > value)
            case "gte":
                return bool(x >= value)
        raise ValueError(f"unknown query operator {op!r}")

    def predicate(props: Mapping[str, Any]) -> bool:
        x = props.get(name, sentinel)
        return x is not sentinel and compare(x)

    return predicate


def check_query(query: Any) -> list[tuple[str, str, Any]]:
    """The ``(property, operator, operand)`` triples of a query-extension dict."""
    if not isinstance(query, Mapping):
        raise TypeError(
            "query must be a dict like {'eo:cloud_cover': {'lt': 10}}; "
            f"got {type(query).__name__}"
        )
    out = []
    for name, ops in query.items():
        if not isinstance(ops, Mapping) or not ops:
            raise ValueError(f"query on {name!r}: expected {{operator: value}}")
        for op, value in ops.items():
            if op not in OPERATORS:
                raise ValueError(
                    f"query on {name!r}: unknown operator {op!r}, expected one of "
                    + ", ".join(OPERATORS)
                )
            if op == "in" and (
                isinstance(value, (str, Mapping)) or not hasattr(value, "__iter__")
            ):
                raise ValueError(f"query on {name!r}: 'in' needs a list")
            out.append((str(name), op, list(value) if op == "in" else value))
    return out
