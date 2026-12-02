"""Datetime intervals in nanoseconds, and query-extension operators on indexes."""

import datetime as dt

import icechunk as ic
import pytest

from icechunk_stac._query import NOTHING, index_leaf, python_predicate
from icechunk_stac._time import NS, format_ns, parse_instant, parse_interval

UTC = dt.UTC
T0 = parse_instant("2024-03-01T00:00:00Z")


def test_parse_instant() -> None:
    assert T0 == int(dt.datetime(2024, 3, 1, tzinfo=UTC).timestamp()) * NS
    assert parse_instant("2024-03-01T01:00:00+01:00") == T0
    assert parse_instant("2024-03-01T00:00:00") == T0  # naive is UTC
    assert parse_instant(dt.datetime(2024, 3, 1)) == T0
    assert parse_instant("2024-03-01T00:00:00.000000001Z") == T0 + 1
    assert parse_instant("2024-03-01t00:00:00.5z") == T0 + NS // 2
    for bad in ("2024-13-01T00:00:00Z", "yesterday", "2024-03-01T00:00:00.0000000001Z"):
        with pytest.raises(ValueError):
            parse_instant(bad)
    assert format_ns(T0 + 1) == "2024-03-01T00:00:00.000000001Z"
    assert format_ns(-1) == "1969-12-31T23:59:59.999999999Z"


def test_parse_interval() -> None:
    day = 86400 * NS
    assert parse_interval("2024-03-01T00:00:00Z") == (T0, T0)
    assert parse_interval("2024-03-01") == (T0, T0 + day - 1)
    assert parse_interval(dt.date(2024, 3, 1)) == (T0, T0 + day - 1)
    assert parse_interval("2024-03") == (T0, T0 + 31 * day - 1)
    assert parse_interval("2024-12")[1] == parse_instant("2025-01-01T00:00:00Z") - 1
    assert parse_interval("2024") == (
        parse_instant("2024-01-01T00:00:00Z"),
        parse_instant("2025-01-01T00:00:00Z") - 1,
    )
    assert parse_interval("2024-03-01/2024-03-02") == (T0, T0 + 2 * day - 1)
    assert parse_interval("../2024-03-01T00:00:00Z") == (None, T0)
    assert parse_interval("2024-03-01T00:00:00Z/") == (T0, None)
    assert parse_interval(("2024-03-01T00:00:00Z", None)) == (T0, None)
    assert parse_interval([dt.datetime(2024, 3, 1, tzinfo=UTC), ".."]) == (T0, None)
    for bad in ("a/b/c", "../..", "2024-03-02/2024-03-01", None, (1, 2, 3)):
        with pytest.raises((ValueError, TypeError)):
            parse_interval(bad)


def test_index_leaf() -> None:
    assert index_leaf("i", "int64", "lt", 20.5) == ic.Range("i", hi=21)
    assert index_leaf("i", "int64", "lte", 20) == ic.Range("i", hi=21)
    assert index_leaf("i", "int64", "gt", 9.5) == ic.Range("i", lo=10)
    assert index_leaf("i", "int64", "gte", 9.5) == ic.Range("i", lo=10)
    assert index_leaf("i", "int64", "eq", 3.0) == ic.Eq("i", 3)
    assert index_leaf("i", "int64", "eq", 3.5) is NOTHING
    assert index_leaf("i", "int64", "eq", "3") is None  # evaluated in Python
    assert index_leaf("f", "float64", "gt", 1) == ic.Range("f", lo=1.0000000000000002)
    assert index_leaf("s", "string", "lte", "b") == ic.Range("s", hi="b\x00")
    assert index_leaf("s", "string", "neq", "b") == ic.Range("s", hi="b") | ic.Range(
        "s", lo="b\x00"
    )
    assert index_leaf("s", "string", "in", ["a", "b"]) == ic.Eq("s", "a") | ic.Eq(
        "s", "b"
    )
    assert index_leaf("s", "string", "in", []) is NOTHING
    assert index_leaf("b", "bool", "neq", True) == ic.Eq("b", False)
    assert index_leaf("b", "bool", "lt", True) is None
    assert index_leaf("t", "timestamp", "lte", "2024-03-01T00:00:00Z") == ic.Range(
        "t", hi="2024-03-01T00:00:00.000000001Z"
    )
    assert index_leaf("t", "timestamp", "lt", "soon") is None


def test_python_predicate() -> None:
    assert python_predicate("x", "lt", 5)({"x": 4})
    assert not python_predicate("x", "lt", 5)({"x": "4"})
    assert not python_predicate("x", "neq", 5)({})
    assert not python_predicate("x", "neq", 5)({"x": True})
    assert python_predicate("x", "in", ["a", 1])({"x": 1})
    assert not python_predicate("x", "in", [1])({"x": True})


def test_public_search_compiler() -> None:
    import icechunk_stac as ist
    from icechunk_stac import _query, search

    # public at the top level, and still where they were
    assert ist.compile_search is search.compile_search
    assert ist.Plan is search.Plan
    assert ist.Nothing is search.Nothing is _query.Nothing
    assert ist.NOTHING is search.NOTHING is _query.NOTHING
    props = {"eo:cloud_cover": ("stac:prop:eo:cloud_cover", "float64")}
    plan = ist.compile_search(props, query={"eo:cloud_cover": {"lt": 10}})
    assert plan.index_only and not plan.matches_nothing
    assert plan.keep({"properties": {}})
    plan = ist.compile_search(props, query={"view:off_nadir": {"lt": 5}})
    assert not plan.index_only
    assert plan.keep({"properties": {"view:off_nadir": 1}})
    assert not plan.keep({"properties": {"view:off_nadir": 9}})
    plan = ist.compile_search(props, ids=[])
    assert plan.matches_nothing and plan.query is ist.NOTHING


def test_datetime_with_and_without_intervals() -> None:
    import json

    import icechunk_stac as ist

    def indexes(plan: ist.Plan) -> set[str]:
        assert not isinstance(plan.query, ist.Nothing)
        text = json.dumps(plan.query.to_json())
        return {
            name
            for name in ("datetime", "start_datetime", "end_datetime")
            if f'"stac:{name}"' in text
        }

    both = ist.compile_search({}, datetime="2024-03")
    assert indexes(both) == {"datetime", "start_datetime", "end_datetime"}
    only = ist.compile_search({}, datetime="2024-03", has_intervals=False)
    assert indexes(only) == {"datetime"}
    assert not isinstance(only.query, ist.Nothing)
    assert (
        only.query.to_json()
        == ic.Range(
            "stac:datetime",
            format_ns(T0),
            format_ns(parse_instant("2024-04-01T00:00:00Z")),
        ).to_json()
    )
