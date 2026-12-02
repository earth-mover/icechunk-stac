"""Catalog writes and searches against a brute-force oracle over the same items."""

import datetime as dt
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import icechunk as ic
import numpy as np
import pystac
import pytest
import shapely
import shapely.geometry
from icechunk.query import ValueType

import icechunk_stac as ist

UTC = dt.UTC
N_ITEMS = 360
PROPERTY_INDEXES: dict[str, ValueType] = {
    "eo:cloud_cover": "float64",
    "platform": "string",
    "sat:relative_orbit": "int64",
}
LO = dt.datetime(2024, 3, 1, tzinfo=UTC)
HI = dt.datetime(2024, 3, 31, 23, 59, 59, tzinfo=UTC)
SECOND = dt.timedelta(seconds=1)


# -- generated items --------------------------------------------------------------


def box_polygon(w: float, s: float, e: float, n: float) -> dict[str, Any]:
    """A GeoJSON polygon, or a multipolygon split at the antimeridian if w > e."""

    def ring(a: float, b: float) -> list[list[list[float]]]:
        return [[[a, s], [b, s], [b, n], [a, n], [a, s]]]

    if w > e:
        return {"type": "MultiPolygon", "coordinates": [ring(w, 180.0), ring(-180.0, e)]}
    return {"type": "Polygon", "coordinates": ring(w, e)}


def make_item(
    item_id: str,
    collection: str,
    bbox: list[float],
    *,
    datetime: dt.datetime | None,
    start: dt.datetime | None = None,
    end: dt.datetime | None = None,
    props: dict[str, Any] | None = None,
    geometry: dict[str, Any] | None = None,
) -> pystac.Item:
    properties = dict(props or {})
    if start is not None:
        properties["start_datetime"] = start.isoformat().replace("+00:00", "Z")
        properties["end_datetime"] = end.isoformat().replace("+00:00", "Z")  # type: ignore[union-attr]
    return pystac.Item(
        item_id,
        geometry or box_polygon(*bbox),
        bbox,
        datetime,
        properties,
        collection=collection,
    )


def random_item(rng: np.random.Generator, i: int) -> pystac.Item:
    collection = "sentinel" if i % 3 else "landsat"
    size = 1.0 if collection == "sentinel" else 1.7
    w = float(rng.uniform(-180, 180 - size))
    s = float(rng.uniform(-60, 70))
    bbox = [round(w, 3), round(s, 3), round(w + size, 3), round(s + size, 3)]
    t = dt.datetime(2024, 1, 1, tzinfo=UTC) + dt.timedelta(
        seconds=int(rng.integers(0, 200 * 86400))
    )
    props: dict[str, Any] = {
        "eo:cloud_cover": round(float(rng.uniform(0, 100)), 2),
        "platform": str(rng.choice(["sentinel-2a", "sentinel-2b", "landsat-9"])),
        "sat:relative_orbit": int(rng.integers(1, 144)),
        "view:off_nadir": round(float(rng.uniform(0, 15)), 2),
    }
    if i % 7 == 0:
        del props["view:off_nadir"]  # a missing non-indexed property
    if collection == "landsat" and i % 4 == 0:
        return make_item(
            f"item-{i:04}",
            collection,
            bbox,
            datetime=None,
            start=t,
            end=t + dt.timedelta(days=int(rng.integers(0, 20))),
            props=props,
        )
    return make_item(f"item-{i:04}", collection, bbox, datetime=t, props=props)


def edge_items() -> list[pystac.Item]:
    """Items on the boundaries of the [LO, HI] interval, and across the antimeridian."""
    b = [10.0, 10.0, 11.0, 11.0]
    p = {"eo:cloud_cover": 5.0, "platform": "edge", "sat:relative_orbit": 1}
    return [
        make_item("edge-lo", "sentinel", b, datetime=LO, props=p),
        make_item("edge-hi", "sentinel", b, datetime=HI, props=p),
        make_item("edge-before", "sentinel", b, datetime=LO - SECOND, props=p),
        make_item("edge-after", "sentinel", b, datetime=HI + SECOND, props=p),
        make_item(
            "span-ends-at-lo",
            "landsat",
            b,
            datetime=None,
            start=LO - 9 * SECOND,
            end=LO,
            props=p,
        ),
        make_item(
            "span-starts-at-hi",
            "landsat",
            b,
            datetime=None,
            start=HI,
            end=HI + 9 * SECOND,
            props=p,
        ),
        make_item(
            "span-before",
            "landsat",
            b,
            datetime=None,
            start=LO - 9 * SECOND,
            end=LO - SECOND,
            props=p,
        ),
        make_item(
            "span-covers",
            "landsat",
            b,
            datetime=None,
            start=LO - SECOND,
            end=HI + SECOND,
            props=p,
        ),
        make_item(
            "antimeridian", "sentinel", [179.0, -1.0, -179.0, 1.0], datetime=LO, props=p
        ),
    ]


# -- the oracle ---------------------------------------------------------------------


def parse(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def x_intervals(b: list[float]) -> list[tuple[float, float]]:
    w, _, e, _ = b
    return [(w, math.inf), (-math.inf, e)] if w > e else [(w, e)]


def boxes_meet(a: list[float], b: list[float]) -> bool:
    return (
        a[1] <= b[3]
        and b[1] <= a[3]
        and any(
            a0 <= b1 and b0 <= a1
            for a0, a1 in x_intervals(a)
            for b0, b1 in x_intervals(b)
        )
    )


def in_interval(
    d: dict[str, Any], lo: dt.datetime | None, hi: dt.datetime | None
) -> bool:
    p = d["properties"]

    def ok_lo(t: dt.datetime) -> bool:
        return lo is None or lo <= t

    def ok_hi(t: dt.datetime) -> bool:
        return hi is None or t <= hi

    if p.get("datetime") and ok_lo(parse(p["datetime"])) and ok_hi(parse(p["datetime"])):
        return True
    if p.get("start_datetime") and p.get("end_datetime"):
        return ok_hi(parse(p["start_datetime"])) and ok_lo(parse(p["end_datetime"]))
    return False


def compare(op: str, x: Any, v: Any) -> bool:
    if x is None:
        return False
    if op == "in":
        return x in v
    if isinstance(x, str) != isinstance(v, str):
        return False
    result: bool = {
        "eq": x == v,
        "neq": x != v,
        "lt": x < v,
        "lte": x <= v,
        "gt": x > v,
        "gte": x >= v,
    }[op]
    return result


Pred = Callable[[dict[str, Any]], bool]


def query_pred(name: str, op: str, v: Any) -> Pred:
    return lambda d: compare(op, d["properties"].get(name), v)


@dataclass
class Oracle:
    items: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def put(self, item: pystac.Item) -> None:
        d = item.to_dict(include_self_link=False, transform_hrefs=False)
        d.pop("links")
        self.items[(d["collection"], d["id"])] = d

    def path(self, d: dict[str, Any]) -> str:
        p = d["properties"]
        t = parse(p.get("datetime") or p["start_datetime"])
        return f"/{d['collection']}/{t:%Y/%m/%d}/{d['id']}"

    def search(
        self,
        *,
        ids: list[str] | None = None,
        collections: list[str] | None = None,
        bbox: list[float] | None = None,
        intersects: dict[str, Any] | None = None,
        interval: tuple[dt.datetime | None, dt.datetime | None] | None = None,
        query: dict[str, dict[str, Any]] | None = None,
    ) -> list[str]:
        """Matching paths in node-key order (every item is at the same depth)."""
        preds: list[Pred] = []
        if ids is not None:
            preds.append(lambda d: d["id"] in ids)
        if collections is not None:
            preds.append(lambda d: d["collection"] in collections)
        if bbox is not None:
            preds.append(lambda d: boxes_meet(d["bbox"], bbox))
        if intersects is not None:
            g = shapely.geometry.shape(intersects)
            preds.append(lambda d: g.intersects(shapely.geometry.shape(d["geometry"])))
        if interval is not None:
            preds.append(lambda d: in_interval(d, *interval))
        for name, ops in (query or {}).items():
            for op, v in ops.items():
                preds.append(query_pred(name, op, v))
        paths = [self.path(d) for d in self.items.values() if all(p(d) for p in preds)]
        return sorted(paths, key=lambda p: p.split("/"))


@dataclass
class World:
    repo: ic.Repository
    catalog: ist.Catalog
    oracle: Oracle
    data_item: str


def collection(cid: str) -> pystac.Collection:
    extent = pystac.Extent(
        pystac.SpatialExtent([[-180.0, -90.0, 180.0, 90.0]]),
        pystac.TemporalExtent([[dt.datetime(2024, 1, 1, tzinfo=UTC), None]]),
    )
    return pystac.Collection(cid, f"the {cid} collection", extent, license="CC-BY-4.0")


@pytest.fixture(scope="module")
def world() -> World:
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat = ist.Catalog.create(
        repo, id="test", description="test catalog", property_indexes=PROPERTY_INDEXES
    )
    oracle = Oracle()
    rng = np.random.default_rng(42)
    items = [random_item(rng, i) for i in range(N_ITEMS)]
    with cat.transaction(message="collections and edges") as tx:
        tx.add_collection(collection("sentinel"))
        tx.add_collection(collection("landsat"))
        for item in edge_items():
            tx.add_item(item)
            oracle.put(item)
    third = N_ITEMS // 3
    for c in range(3):
        with cat.transaction(message=f"batch {c}") as tx:
            for item in items[c * third : (c + 1) * third]:
                tx.add_item(item)
                oracle.put(item)
            if c >= 1:
                # updates (one moves to another partition) and deletes of earlier items
                for item in items[(c - 1) * third : (c - 1) * third + 5]:
                    new = item.clone()
                    new.properties["eo:cloud_cover"] = 99.5
                    if item.id.endswith("1") and new.datetime is not None:
                        new.datetime = new.datetime + dt.timedelta(days=3)
                    tx.update_item(new)
                    oracle.put(new)
                for item in items[(c - 1) * third + 10 : (c - 1) * third + 13]:
                    tx.delete_item(item.id, item.collection_id or "")
                    del oracle.items[(item.collection_id or "", item.id)]
    data_item = make_item(
        "with-data",
        "sentinel",
        [1.0, 1.0, 2.0, 2.0],
        datetime=LO,
        props={"platform": "x"},
    )
    with cat.transaction(message="data") as tx:
        tx.add_item(data_item, data={"red": np.arange(12.0).reshape(3, 4)})
    data_item.add_asset(
        "red", pystac.Asset("red", media_type=ist.ZARR_MEDIA_TYPE, roles=["data"])
    )
    oracle.put(data_item)
    return World(repo, cat, oracle, "with-data")


def paths(s: ist.ItemSearch) -> list[str]:
    out = s.paths()
    assert len(out) == len(set(out))
    return out


# -- searches -----------------------------------------------------------------------

POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[-20.0, 0.0], [40.0, -10.0], [60.0, 50.0], [0.0, 60.0], [-20.0, 0.0]]
    ],
}
CASES: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ("empty", {}, {}),
    (
        "ids",
        {"ids": ["item-0001", "item-0100", "edge-lo", "nope"]},
        {"ids": ["item-0001", "item-0100", "edge-lo", "nope"]},
    ),
    ("ids-str", {"ids": "item-0002,item-0003"}, {"ids": ["item-0002", "item-0003"]}),
    ("collections", {"collections": ["landsat"]}, {"collections": ["landsat"]}),
    ("collections-none", {"collections": ["nope"]}, {"collections": ["nope"]}),
    ("bbox", {"bbox": [-30, -20, 60, 40]}, {"bbox": [-30, -20, 60, 40]}),
    ("bbox6", {"bbox": [-30, -20, 0, 60, 40, 100]}, {"bbox": [-30, -20, 60, 40]}),
    ("bbox-antimeridian", {"bbox": [170, -30, -170, 30]}, {"bbox": [170, -30, -170, 30]}),
    (
        "bbox-point",
        {"bbox": [10.5, 10.5, 10.5, 10.5]},
        {"bbox": [10.5, 10.5, 10.5, 10.5]},
    ),
    ("intersects", {"intersects": POLYGON}, {"intersects": POLYGON}),
    (
        "datetime-closed",
        {"datetime": f"{LO.isoformat()}/{HI.isoformat()}"},
        {"interval": (LO, HI)},
    ),
    (
        "datetime-open-start",
        {"datetime": f"../{HI.isoformat()}"},
        {"interval": (None, HI)},
    ),
    ("datetime-open-end", {"datetime": f"{LO.isoformat()}/.."}, {"interval": (LO, None)}),
    ("datetime-empty-end", {"datetime": f"{LO.isoformat()}/"}, {"interval": (LO, None)}),
    ("datetime-instant", {"datetime": LO}, {"interval": (LO, LO)}),
    ("datetime-tuple", {"datetime": (LO, None)}, {"interval": (LO, None)}),
    (
        "datetime-month",
        {"datetime": "2024-03"},
        {"interval": (LO, HI.replace(microsecond=999999))},
    ),
    (
        "datetime-offset",
        {"datetime": "2024-03-01T01:00:00+01:00/2024-03-31T23:59:59Z"},
        {"interval": (LO, HI)},
    ),
    (
        "query-indexed-float",
        {"query": {"eo:cloud_cover": {"lt": 20}}},
        {"query": {"eo:cloud_cover": {"lt": 20}}},
    ),
    (
        "query-indexed-lte-gte",
        {"query": {"eo:cloud_cover": {"lte": 50.5, "gte": 10}}},
        {"query": {"eo:cloud_cover": {"lte": 50.5, "gte": 10}}},
    ),
    (
        "query-indexed-string",
        {"query": {"platform": {"eq": "sentinel-2b"}}},
        {"query": {"platform": {"eq": "sentinel-2b"}}},
    ),
    (
        "query-indexed-neq",
        {"query": {"platform": {"neq": "sentinel-2b"}}},
        {"query": {"platform": {"neq": "sentinel-2b"}}},
    ),
    (
        "query-indexed-string-range",
        {"query": {"platform": {"gt": "landsat-9", "lte": "sentinel-2a"}}},
        {"query": {"platform": {"gt": "landsat-9", "lte": "sentinel-2a"}}},
    ),
    (
        "query-indexed-in",
        {"query": {"platform": {"in": ["landsat-9", "edge"]}}},
        {"query": {"platform": {"in": ["landsat-9", "edge"]}}},
    ),
    (
        "query-int-fraction",
        {"query": {"sat:relative_orbit": {"lt": 20.5, "gt": 9.5}}},
        {"query": {"sat:relative_orbit": {"lt": 20.5, "gt": 9.5}}},
    ),
    (
        "query-int-eq-fraction",
        {"query": {"sat:relative_orbit": {"eq": 20.5}}},
        {"query": {"sat:relative_orbit": {"eq": 20.5}}},
    ),
    (
        "query-int-neq",
        {"query": {"sat:relative_orbit": {"neq": 7}}},
        {"query": {"sat:relative_orbit": {"neq": 7}}},
    ),
    (
        "query-python",
        {"query": {"view:off_nadir": {"lt": 5}}},
        {"query": {"view:off_nadir": {"lt": 5}}},
    ),
    (
        "query-python-neq",
        {"query": {"view:off_nadir": {"neq": 5}}},
        {"query": {"view:off_nadir": {"neq": 5}}},
    ),
    (
        "query-in-empty",
        {"query": {"platform": {"in": []}}},
        {"query": {"platform": {"in": []}}},
    ),
    (
        "combo-bbox-dt-cloud",
        {
            "bbox": [-180, -60, 180, 0],
            "datetime": "2024-02-01/2024-04-30",
            "query": {"eo:cloud_cover": {"lt": 30}},
        },
        {
            "bbox": [-180, -60, 180, 0],
            "interval": (
                dt.datetime(2024, 2, 1, tzinfo=UTC),
                dt.datetime(2024, 4, 30, 23, 59, 59, 999999, tzinfo=UTC),
            ),
            "query": {"eo:cloud_cover": {"lt": 30}},
        },
    ),
    (
        "combo-collection-platform",
        {"collections": "sentinel", "query": {"platform": {"eq": "sentinel-2a"}}},
        {"collections": ["sentinel"], "query": {"platform": {"eq": "sentinel-2a"}}},
    ),
    (
        "combo-intersects-python",
        {
            "intersects": POLYGON,
            "query": {"view:off_nadir": {"gte": 3}, "eo:cloud_cover": {"lt": 60}},
            "collections": ["sentinel", "landsat"],
        },
        {
            "intersects": POLYGON,
            "query": {"view:off_nadir": {"gte": 3}, "eo:cloud_cover": {"lt": 60}},
            "collections": ["sentinel", "landsat"],
        },
    ),
    (
        "combo-antimeridian-datetime",
        {"bbox": [178, -5, -178, 5], "datetime": LO},
        {"bbox": [178, -5, -178, 5], "interval": (LO, LO)},
    ),
]


@pytest.mark.parametrize(("name", "params", "expect"), CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("fetch", [5, 2000])
def test_search_matches_oracle(
    world: World,
    name: str,
    params: dict[str, Any],
    expect: dict[str, Any],
    fetch: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ist.search, "FETCH", fetch)
    monkeypatch.setattr(ist.search, "SCAN_BATCH", fetch)
    expected = world.oracle.search(**expect)
    s = world.catalog.search(**params, limit=17)
    assert paths(s) == expected
    assert s.matched() == len(expected)
    assert [i.id for i in s.items()] == [p.rsplit("/", 1)[1] for p in expected]
    assert [d["id"] for d in s.items_as_dicts()] == [
        p.rsplit("/", 1)[1] for p in expected
    ]


def test_searches_are_not_trivial(world: World) -> None:
    total = len(world.oracle.items)
    sizes = {name: len(world.oracle.search(**expect)) for name, _, expect in CASES}
    assert sizes["empty"] == total
    for name, n in sizes.items():
        if name not in ("collections-none", "query-in-empty", "query-int-eq-fraction"):
            assert 0 < n, name
            if name not in (
                "empty",
                "query-python-neq",
                "datetime-open-start",
                "datetime-open-end",
                "datetime-empty-end",
                "query-int-neq",
                "query-indexed-neq",
                "datetime-tuple",
            ):
                assert n < total, name


def test_datetime_edges(world: World) -> None:
    def ids(**kw: Any) -> set[str]:
        return {i.id for i in world.catalog.search(**kw).items()}

    closed = ids(datetime=(LO, HI))
    assert {
        "edge-lo",
        "edge-hi",
        "span-ends-at-lo",
        "span-starts-at-hi",
        "span-covers",
    } <= closed
    assert not {"edge-before", "edge-after", "span-before"} & closed
    assert "edge-hi" not in ids(datetime=(LO, HI - SECOND))
    assert "edge-lo" not in ids(datetime=(LO + SECOND, HI))
    assert "span-ends-at-lo" not in ids(datetime=(LO + SECOND, None))
    assert "span-starts-at-hi" in ids(datetime="../" + HI.isoformat())
    assert "span-starts-at-hi" not in ids(datetime=(None, HI - SECOND))
    # nanoseconds are kept: one nanosecond after LO excludes the item at LO
    assert "edge-lo" not in ids(datetime="2024-03-01T00:00:00.000000001Z/..")
    assert "edge-lo" in ids(datetime="../2024-03-01T00:00:00.000000000Z")
    assert {"edge-lo", "span-ends-at-lo", "span-covers"} <= ids(
        datetime="2024-03-01T00:00:00Z"
    )


def test_antimeridian(world: World) -> None:
    def ids(**kw: Any) -> set[str]:
        return {i.id for i in world.catalog.search(**kw).items()}

    assert "antimeridian" in ids(bbox=[179.5, 0, 179.9, 0.5])
    assert "antimeridian" in ids(bbox=[-179.9, 0, -179.5, 0.5])
    assert "antimeridian" in ids(bbox=[175, -10, -175, 10])
    assert "antimeridian" not in ids(bbox=[-178, -10, 178, 10])
    west = {
        "type": "Polygon",
        "coordinates": [[[-179.8, -0.5], [-179.2, -0.5], [-179.2, 0.5], [-179.8, -0.5]]],
    }
    assert "antimeridian" in ids(intersects=west)


@pytest.mark.parametrize("fetch", [1, 7, 2000])
def test_paging(world: World, fetch: int, monkeypatch: pytest.MonkeyPatch) -> None:
    # index queries read max(limit, FETCH) records: a small FETCH pages with `after`
    monkeypatch.setattr(ist.search, "FETCH", fetch)
    monkeypatch.setattr(ist.search, "SCAN_BATCH", fetch + 3)
    expected = world.oracle.search()
    s = world.catalog.search(limit=50)
    pages = list(s.pages())
    assert [len(p.items) for p in pages[:-1]] == [50] * (len(pages) - 1)
    got = [i.id for p in pages for i in p.items]
    assert got == [p.rsplit("/", 1)[1] for p in expected]
    assert len(set(got)) == len(got)
    assert [d["id"] for p in s.pages_as_dicts() for d in p["features"]] == got
    # max_items caps the items, not the pages' size
    capped = world.catalog.search(limit=30, max_items=75)
    assert [len(p.items) for p in capped.pages()] == [30, 30, 15]
    assert len(capped.item_collection().items) == 75
    assert capped.matched() == len(expected)
    assert world.catalog.search(max_items=0).paths() == []
    # with a Python filter, pages are still full, and concatenate to the result
    q = {"view:off_nadir": {"lt": 7}}
    expected_q = world.oracle.search(query=q)
    s = world.catalog.search(query=q, limit=13)
    sizes = [len(p.items) for p in s.pages()]
    assert all(n == 13 for n in sizes[:-1]) and 0 < sizes[-1] <= 13
    assert paths(s) == expected_q
    capped = world.catalog.search(query=q, limit=13, max_items=40)
    assert [len(p.items) for p in capped.pages()] == [13, 13, 13, 1]
    assert capped.paths() == expected_q[:40]


def test_matched_index_only_and_filtered(world: World) -> None:
    indexed = world.catalog.search(
        query={"eo:cloud_cover": {"lt": 25}}, bbox=[-90, -60, 90, 60]
    )
    assert indexed.index_only
    assert indexed.matched() == len(
        world.oracle.search(query={"eo:cloud_cover": {"lt": 25}}, bbox=[-90, -60, 90, 60])
    )
    filtered = world.catalog.search(query={"view:off_nadir": {"gt": 10}})
    assert not filtered.index_only
    n = len(world.oracle.search(query={"view:off_nadir": {"gt": 10}}))
    # the index candidates are every item: a count query would be wrong
    assert filtered.index_query is not None
    assert world.catalog.session.query(filtered.index_query, "count") > n
    assert filtered.matched() == n
    nothing = world.catalog.search(query={"platform": {"in": []}})
    assert nothing.matched() == 0 and nothing.index_query is None


def test_get_item_and_collections(world: World) -> None:
    cat = world.catalog
    assert [c.id for c in cat.get_collections()] == ["landsat", "sentinel"]
    coll = cat.get_collection("landsat")
    assert coll is not None and coll.license == "CC-BY-4.0"
    assert coll.get_root() is cat.root
    with pytest.raises(KeyError):
        cat.get_collection("nope")
    assert cat.get_collection("nope", missing_ok=True) is None
    item = cat.get_item("edge-lo")
    assert item is not None and item.collection_id == "sentinel"
    assert cat.get_item("edge-lo", collection="landsat") is None
    assert cat.get_item("nope") is None
    # links are rebuilt and resolve through the repository
    assert item.get_self_href() == "icechunk://repo/sentinel/2024/03/01/edge-lo"
    parent = item.get_collection()
    assert parent is not None and parent.id == "sentinel"
    assert item.get_root() is cat.root
    assert {link.rel for link in item.links} == {"self", "parent", "collection", "root"}


def test_round_trip(world: World) -> None:
    for (coll, item_id), expected in world.oracle.items.items():
        item = world.catalog.get_item(item_id, coll)
        assert item is not None
        d = item.to_dict(transform_hrefs=False)
        d.pop("links")
        assert d == expected, item_id


def test_updates_and_deletes(world: World) -> None:
    cat = world.catalog
    third = N_ITEMS // 3
    rng = np.random.default_rng(42)
    items = [random_item(rng, i) for i in range(N_ITEMS)]
    for item in items[:5]:
        got = cat.get_item(item.id)
        assert got is not None and got.properties["eo:cloud_cover"] == 99.5
    moved = items[1]  # "item-0001" moved three days later
    assert moved.datetime is not None
    got = cat.get_item(moved.id)
    assert got is not None and got.datetime == moved.datetime + dt.timedelta(days=3)
    assert cat.item_path(moved.id).split("/")[2:5] == f"{got.datetime:%Y/%m/%d}".split(
        "/"
    )
    assert cat.search(ids=[moved.id]).matched() == 1
    for item in items[10:13] + items[third + 10 : third + 13]:
        assert cat.get_item(item.id) is None
    # the history is kept: the first batch's catalog doesn't have the later items
    snapshots = list(world.repo.ancestry(branch="main"))
    first = ist.Catalog.open(world.repo, snapshot_id=snapshots[-4].id)
    assert first.search().matched() == len(edge_items()) + third


def test_add_existing_item_fails(world: World) -> None:
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat = ist.Catalog.create(repo, id="t", description="d")
    item = edge_items()[0]
    with cat.transaction(message="one") as tx:
        tx.add_collection(collection("sentinel"))
        tx.add_item(item)
        with pytest.raises(ValueError, match="already written"):
            tx.add_item(item)
    with (
        pytest.raises(ValueError, match="already exists"),
        cat.transaction(message="two") as tx,
    ):
        tx.add_item(item)
    # nothing was committed by the failed transaction
    assert len(list(repo.ancestry(branch="main"))) == 3
    with cat.transaction(message="three") as tx:
        tx.delete_item(item.id, "sentinel")
        tx.add_item(item)  # delete then add is a replacement
    assert cat.search().matched() == 1


def test_validation(world: World) -> None:
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat = ist.Catalog.create(repo, id="t", description="d")
    good = edge_items()[0]
    with pytest.raises(ValueError, match="already holds"):
        ist.Catalog.create(repo, id="t", description="d")
    with cat.transaction(message="x") as tx:
        with pytest.raises(ValueError, match="does not exist"):
            tx.add_item(good)
        tx.add_collection(collection("sentinel"))
        with pytest.raises(ValueError, match="exists"):
            tx.add_collection(collection("sentinel"))
        no_time = good.clone()
        no_time.id = "no-time"
        no_time.datetime = None
        with pytest.raises(ValueError, match="datetime"):
            tx.add_item(no_time)
        no_bbox = good.clone()
        no_bbox.id = "no-bbox"
        no_bbox.bbox = None
        with pytest.raises(ValueError, match="bbox"):
            tx.add_item(no_bbox)
        bad_id = good.clone()
        bad_id.id = "a/b"
        with pytest.raises(ValueError, match="node name"):
            tx.add_item(bad_id)
        no_coll = good.clone()
        no_coll.collection_id = None
        with pytest.raises(ValueError, match="collection"):
            tx.add_item(no_coll)
        with pytest.raises(KeyError):
            tx.update_item(good)
    with pytest.raises(ValueError, match="together"):
        cat.search(bbox=[0, 0, 1, 1], intersects=POLYGON)
    with pytest.raises(ValueError, match="south"):
        cat.search(bbox=[0, 1, 1, 0])
    with pytest.raises(ValueError, match="start is after end"):
        cat.search(datetime="2024-02-01/2024-01-01")
    with pytest.raises(ValueError, match="both ends"):
        cat.search(datetime="../..")
    with pytest.raises(ValueError, match="unknown operator"):
        cat.search(query={"x": {"like": 1}})
    with pytest.raises(TypeError, match="query must be a dict"):
        cat.search(query=["eo:cloud_cover<10"])  # type: ignore[arg-type]


def test_intersects_without_shapely(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    real_import = builtins.__import__

    def no_shapely(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "shapely" or name.startswith("shapely."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_shapely)
    with pytest.raises(ImportError, match="needs shapely"):
        world.catalog.search(intersects=POLYGON)


def test_geo_interface(world: World) -> None:
    geom = shapely.geometry.shape(POLYGON)
    expected = world.oracle.search(intersects=POLYGON)
    assert world.catalog.search(intersects=geom).paths() == expected
    feature = {"type": "Feature", "geometry": POLYGON, "properties": {}}
    assert world.catalog.search(intersects=feature).paths() == expected


def test_data_items(world: World) -> None:
    xr = pytest.importorskip("xarray")
    cat = world.catalog
    item = cat.get_item(world.data_item)
    assert item is not None
    asset = item.assets["red"]
    assert asset.href == "red" and asset.media_type == ist.ZARR_MEDIA_TYPE
    ds = cat.open_dataset(item)
    np.testing.assert_array_equal(ds["red"].values, np.arange(12.0).reshape(3, 4))
    with pytest.raises(ValueError, match="no data arrays"):
        cat.open_dataset("edge-lo")
    # an xarray Dataset, then an update keeping the arrays, then one replacing them
    temp = xr.Dataset(
        {"temp": (("y", "x"), np.ones((2, 3)))},
        coords={"y": [0.5, 1.5], "x": [0.0, 1, 2]},
    )
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat2 = ist.Catalog.create(repo, id="t", description="d")
    it = edge_items()[0]
    with cat2.transaction(message="x") as tx:
        tx.add_collection(collection("sentinel"))
        tx.add_item(it, data=temp)
    xr.testing.assert_identical(cat2.open_dataset(it.id), temp)
    stored = cat2.get_item(it.id)
    assert stored is not None and set(stored.assets) == {"temp"}
    stored.properties["eo:cloud_cover"] = 1.0
    with cat2.transaction(message="update") as tx:
        tx.update_item(stored)
    xr.testing.assert_identical(cat2.open_dataset(it.id), temp)
    moved = stored.clone()
    moved.datetime = LO + dt.timedelta(days=1)
    with (
        pytest.raises(ValueError, match="pass data="),
        cat2.transaction(message="m") as tx,
    ):
        tx.update_item(moved)
    with cat2.transaction(message="m") as tx:
        tx.update_item(moved, data={"other": np.zeros(4)})
    ds = cat2.open_dataset(it.id)
    assert list(ds.data_vars) == ["other"]
    assert cat2.item_path(it.id) == "/sentinel/2024/03/02/edge-lo"


def test_custom_partition() -> None:
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat = ist.Catalog.create(repo, id="t", description="d", partition="%Y")
    items = edge_items()
    with cat.transaction(message="x") as tx:
        tx.add_collection(collection("sentinel"))
        tx.add_collection(collection("landsat"))
        for it in items:
            tx.add_item(it)
    assert cat.item_path("edge-lo") == "/sentinel/2024/edge-lo"
    by_platform = ist.Catalog.open(repo, partition=lambda i: i.properties["platform"])
    extra = make_item(
        "extra", "sentinel", [0, 0, 1, 1], datetime=LO, props={"platform": "p9"}
    )
    with by_platform.transaction(message="y") as tx:
        tx.add_item(extra)
    assert by_platform.item_path("extra") == "/sentinel/p9/extra"
    # different depths still page correctly
    assert sorted(by_platform.search(limit=2).paths()) == sorted(
        by_platform.search(limit=100).paths()
    )
    assert by_platform.search(limit=3).matched() == len(items) + 1


def test_has_intervals(world: World) -> None:
    def intervals(c: ist.Catalog) -> bool:
        return c.has_intervals

    assert intervals(world.catalog)  # the landsat spans
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat = ist.Catalog.create(repo, id="t", description="d")
    instants = [i for i in edge_items() if i.datetime is not None]
    with cat.transaction(message="x") as tx:
        tx.add_collection(collection("sentinel"))
        for it in instants:
            tx.add_item(it)
    assert not intervals(cat)
    s = cat.search(datetime=(LO, HI))
    assert s.index_query is not None
    assert "stac:start_datetime" not in str(s.index_query.to_json())
    assert {i.id for i in s.items()} == {"edge-lo", "edge-hi", "antimeridian"}
    # an item with an interval turns the full query back on, from the next snapshot
    span = next(i for i in edge_items() if i.id == "span-covers")
    span.collection_id = "sentinel"
    with cat.transaction(message="y") as tx:
        tx.add_item(span)
    assert intervals(cat)
    s = cat.search(datetime=(LO, HI))
    assert "stac:start_datetime" in str(s.index_query)
    assert "span-covers" in {i.id for i in s.items()}


def follow(s: ist.ItemSearch, limit: int, *, as_dicts: bool = False) -> list[list[str]]:
    """The paths of every page of `s`, following the tokens."""
    pages: list[list[str]] = []
    token = None
    while True:
        if as_dicts:
            dpage = s.page_as_dicts(limit, after=token)
            assert [d["id"] for d in dpage.items] == [
                p.rsplit("/", 1)[1] for p in dpage.paths
            ]
            paths, token = dpage.paths, dpage.next
        else:
            page = s.page(limit, after=token)
            assert [i.id for i in page.items] == [p.rsplit("/", 1)[1] for p in page.paths]
            paths, token = page.paths, page.next
        pages.append(paths)
        if token is None:
            return pages
        assert token == paths[-1]


@pytest.mark.parametrize("fetch", [1, 7, 2000])
def test_page_tokens(world: World, fetch: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ist.search, "FETCH", fetch)
    monkeypatch.setattr(ist.search, "SCAN_BATCH", fetch + 3)
    expected = world.oracle.search()
    s = world.catalog.search(limit=50)
    pages = follow(s, 50)
    assert [len(p) for p in pages[:-1]] == [50] * (len(pages) - 1)
    assert [p for page in pages for p in page] == expected
    assert follow(s, 50, as_dicts=True) == pages
    # an exact multiple: the last full page has no token, so no empty page follows
    assert follow(s, len(expected)) == [expected]
    half = len(expected) // 2
    assert len(expected) % 2 == 0
    assert follow(s, half) == [expected[:half], expected[half:]]
    # with a Python filter, each page is filled by as many reads as it takes
    q = {"view:off_nadir": {"lt": 7}}
    expected_q = world.oracle.search(query=q)
    s = world.catalog.search(query=q, limit=13)
    pages = follow(s, 13)
    assert all(len(p) == 13 for p in pages[:-1]) and 0 < len(pages[-1]) <= 13
    assert [p for page in pages for p in page] == expected_q
    sparse = {"view:off_nadir": {"gt": 14.5}}
    expected_sparse = world.oracle.search(query=sparse)
    assert 0 < len(expected_sparse) < len(world.oracle.items) // 10
    assert follow(world.catalog.search(query=sparse), 2) == [
        expected_sparse[i : i + 2] for i in range(0, len(expected_sparse), 2)
    ]


def test_page_is_stateless(world: World) -> None:
    s = world.catalog.search(collections=["landsat"], limit=10)
    first = s.page()
    assert len(first.items) == 10 and first.next is not None
    # another catalog object (another process, say) on the same snapshot resumes it
    other = ist.Catalog.open(world.repo, snapshot_id=world.catalog.session.snapshot_id)
    second = other.search(collections=["landsat"]).page(10, after=first.next)
    expected = world.oracle.search(collections=["landsat"])
    assert first.paths + second.paths == expected[:20]
    # max_items caps pages() and items(), not page(): a token carries no count
    capped = world.catalog.search(collections=["landsat"], max_items=5)
    assert len(capped.page(10).items) == 10
    nothing = world.catalog.search(ids=[])
    assert nothing.page() == ist.ItemPage([], [], None)
    with pytest.raises(ValueError, match="page token"):
        s.page(after="not-a-path")
    with pytest.raises(ValueError, match="limit"):
        s.page(0)


def test_from_session(world: World) -> None:
    snapshot = world.catalog.session.snapshot_id
    session = world.repo.readonly_session(snapshot_id=snapshot)
    cat = ist.Catalog.from_session(session)
    assert cat.session is session and cat.repo is None and cat.branch is None
    assert cat.search().paths() == world.catalog.search().paths()
    assert cat.get_item("edge-lo") is not None
    with pytest.raises(ValueError, match="repo="):
        cat.transaction(message="x")
    with pytest.raises(ValueError, match="not a STAC Catalog"):
        ist.Catalog.from_session(
            ic.Repository.create(ic.in_memory_storage(), spec_version=3).readonly_session(
                "main"
            )
        )
    # with the repository, it can write; a commit to its branch moves it
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    ist.Catalog.create(repo, id="t", description="d")
    pinned = repo.readonly_session("main")
    writer = ist.Catalog.from_session(pinned, repo=repo)
    with pytest.raises(ValueError, match="not on a branch"):
        writer.transaction(message="x")
    with writer.transaction("main", message="x") as tx:
        tx.add_collection(collection("sentinel"))
    assert writer.session is pinned  # not on the branch: it stays where it was
    assert writer.get_collection("sentinel", missing_ok=True) is None
    on_main = ist.Catalog.from_session(pinned, repo=repo, branch="main")
    with on_main.transaction(message="y") as tx:
        tx.add_item(edge_items()[0])
    assert on_main.session is not pinned
    assert on_main.search().matched() == 1


def test_asset_href(world: World) -> None:
    cat = world.catalog
    path = cat.item_path(world.data_item)
    # no hook: the stored, relative href
    d = cat.get_item_dict(world.data_item)
    assert d is not None and d["assets"]["red"]["href"] == "red"
    assert cat.get_item_dict("nope") is None
    calls: list[tuple[str, str]] = []

    def to_url(item_path: str, key: str, asset: dict[str, Any]) -> str:
        calls.append((item_path, key))
        return f"https://data.example.com{item_path}/{asset['href']}"

    d = cat.get_item_dict(world.data_item, "sentinel", asset_href=to_url)
    assert d is not None and calls == [(path, "red")]
    assert d["assets"]["red"] == {
        "href": f"https://data.example.com{path}/red",
        "type": ist.ZARR_MEDIA_TYPE,
        "roles": ["data"],
    }
    s = cat.search(ids=[world.data_item, "edge-lo"])
    for features in (
        s.page_as_dicts(asset_href=to_url).items,
        list(s.items_as_dicts(asset_href=to_url)),
        s.item_collection_as_dict(asset_href=to_url)["features"],
        next(s.pages_as_dicts(asset_href=to_url))["features"],
    ):
        by_id = {f["id"]: f for f in features}
        assert by_id[world.data_item]["assets"]["red"]["href"].startswith("https://")
        assert by_id["edge-lo"].get("assets") == {}
    # the hook may return a whole asset, or None to keep one
    d = cat.get_item_dict(world.data_item, asset_href=lambda p, k, a: {"href": "x"})
    assert d is not None and d["assets"] == {"red": {"href": "x"}}
    d = cat.get_item_dict(world.data_item, asset_href=lambda p, k, a: None)
    assert d is not None and d["assets"]["red"]["href"] == "red"
    with pytest.raises(TypeError, match="expected a str"):
        cat.get_item_dict(world.data_item, asset_href=lambda p, k, a: 1)  # type: ignore[arg-type,return-value]
    # the alternate convention: the array's node path in the repository
    hook = ist.icechunk_alternate(repository="s3://bucket/cat")
    d = cat.get_item_dict(world.data_item, asset_href=hook)
    assert d is not None
    red = d["assets"]["red"]
    assert red["href"] == "red"
    assert red["alternate"] == {
        "icechunk": {
            "href": f"{path}/red",
            "type": ist.ZARR_MEDIA_TYPE,
            "icechunk:repository": "s3://bucket/cat",
        }
    }
    assert ist.assets.ALTERNATE_ASSETS_EXTENSION in d["stac_extensions"]
    hook = ist.icechunk_alternate(href=lambda p, k, a: f"https://x/{k}")
    d = cat.get_item_dict(world.data_item, asset_href=hook)
    assert d is not None and d["assets"]["red"]["href"] == "https://x/red"
    # absolute hrefs are left alone
    absolute = {"href": "s3://b/k.tif", "type": "image/tiff"}
    assert hook("/c/i", "k", absolute) is None


def test_collection_validation() -> None:
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat = ist.Catalog.create(repo, id="t", description="d")
    with_href = collection("a")
    with_href.extra_fields["item_assets"] = {
        "B04": {"href": "B04", "type": ist.ZARR_MEDIA_TYPE, "roles": ["data"]}
    }
    no_bbox = collection("b")
    no_bbox.extent.spatial.bboxes = []
    bad_bbox = collection("c")
    bad_bbox.extent.spatial.bboxes = [[0.0, 0.0, math.nan, 1.0]]
    no_interval = collection("d")
    no_interval.extent.temporal.intervals = []
    with cat.transaction(message="x") as tx:
        with pytest.raises(ValueError, match=r"item_assets\['B04'\] has an href"):
            tx.add_collection(with_href)
        with pytest.raises(ValueError, match=r"spatial\.bbox"):
            tx.add_collection(no_bbox)
        with pytest.raises(ValueError, match=r"spatial\.bbox"):
            tx.update_collection(bad_bbox)
        with pytest.raises(ValueError, match=r"temporal\.interval"):
            tx.add_collection(no_interval)
        good = collection("good")
        good.extra_fields["item_assets"] = {
            "B04": {"type": ist.ZARR_MEDIA_TYPE, "roles": ["data"], "title": "red"}
        }
        tx.add_collection(good)
    stored = cat.get_collection("good")
    assert stored is not None
    assert stored.to_dict()["item_assets"]["B04"]["title"] == "red"
