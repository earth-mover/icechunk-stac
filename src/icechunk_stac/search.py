"""Item search: STAC API search parameters compiled to an index query, plus the
filters the indexes can't express, evaluated in Python on the returned items."""

import itertools
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import icechunk as ic
import pystac

from icechunk_stac._layout import (
    BBOX_INDEX,
    COLLECTION_INDEX,
    DATETIME_INDEX,
    END_INDEX,
    ID_INDEX,
    START_INDEX,
    stac_dict,
)
from icechunk_stac._query import (
    NOTHING,
    Leaf,
    Nothing,
    check_query,
    index_leaf,
    python_predicate,
)
from icechunk_stac._time import format_ns, parse_interval
from icechunk_stac.assets import AssetHref, publish_assets

if TYPE_CHECKING:
    from icechunk_stac.catalog import Catalog

__all__ = ["NOTHING", "ItemPage", "ItemSearch", "Nothing", "Plan", "compile_search"]

type Record = tuple[str, dict[str, Any]]
type Residual = Callable[[dict[str, Any]], bool]

# every item: an unbounded range over an index every item has an entry in
ALL_ITEMS = ic.Range(ID_INDEX)
# Records read per index query. A query evaluates its whole candidate set whatever its
# limit and `after` (about 13 ms for 50,000 candidates), so short pages are read in
# longer batches; and records cost ~12 µs each to return, so the batch stays bounded.
FETCH = 2000
# The batch doubles from FETCH up to SCAN_BATCH while a reader keeps reading, and
# matched() scans SCAN_BATCH at a time.
SCAN_BATCH = 50_000


def _strings(value: Any, what: str) -> list[str]:
    """`collections` / `ids`: a comma-separated string or an iterable of strings (or
    of objects with an ``id``, like `pystac.Collection`)."""
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    out = []
    for v in value:
        s = getattr(v, "id", v)
        if not isinstance(s, str):
            raise TypeError(f"{what}: expected strings, got {v!r}")
        out.append(s)
    return out


def _bbox(value: Any) -> list[float]:
    """A STAC bbox as ``[west, south, east, north]``: 4 or 6 numbers (or a
    comma-separated string of them); west > east crosses the antimeridian."""
    if isinstance(value, str):
        value = value.split(",")
    try:
        nums = [float(v) for v in value]
    except (TypeError, ValueError) as e:
        raise ValueError(f"bbox {value!r}: expected 4 or 6 numbers") from e
    if len(nums) == 6:
        nums = [nums[0], nums[1], nums[3], nums[4]]
    if len(nums) != 4 or not all(math.isfinite(v) for v in nums):
        raise ValueError(f"bbox {value!r}: expected 4 or 6 finite numbers")
    if nums[1] > nums[3]:
        raise ValueError(f"bbox {value!r}: south is above north")
    return nums


def _geometry(value: Any) -> dict[str, Any]:
    """A GeoJSON geometry dict from a dict (a Feature gives its geometry) or an object
    with ``__geo_interface__``."""
    if hasattr(value, "__geo_interface__"):
        value = value.__geo_interface__
    if not isinstance(value, Mapping) or "type" not in value:
        raise TypeError(
            "intersects: expected a GeoJSON geometry or an object with __geo_interface__"
        )
    if value["type"] == "Feature":
        value = value["geometry"]
    return dict(value)


def _and(parts: list[Leaf]) -> Leaf:
    if any(isinstance(p, Nothing) for p in parts):
        return NOTHING
    qs = [p for p in parts if not isinstance(p, Nothing)]
    if not qs:
        return ALL_ITEMS
    out = qs[0]
    for q in qs[1:]:
        out = out & q
    return out


def _or_eq(index: str, values: list[str]) -> Leaf:
    if not values:
        return NOTHING
    out: ic.Query = ic.Eq(index, values[0])
    for v in values[1:]:
        out = out | ic.Eq(index, v)
    return out


def _on_properties(pred: Callable[[Mapping[str, Any]], bool]) -> Residual:
    def residual(attrs: dict[str, Any]) -> bool:
        return pred(attrs.get("properties") or {})

    return residual


@dataclass(frozen=True)
class ItemPage[T]:
    """One page of a search, from `ItemSearch.page` or `ItemSearch.page_as_dicts`."""

    items: list[T]
    """The page's items, `pystac.Item` or STAC JSON dicts, in node-key order."""
    paths: list[str]
    """The items' node paths."""
    next: str | None
    """The token of the next page (the node path of the page's last item), ``None``
    when no item follows."""


@dataclass
class Plan:
    """A compiled search: the index query and the Python filters on its records.

    `compile_search` makes one; `Catalog.search` runs one. An API server can run a
    plan itself: query the index with `query` (unless it is `NOTHING`), and keep the
    records whose attributes pass `keep`::

        plan = compile_search(catalog.property_indexes, bbox=[0, 0, 10, 10])
        if not plan.matches_nothing:
            recs = session.query(plan.query, "records", limit=100)
            items = [(p, doc) for p, doc in recs if plan.keep(doc["attributes"])]
    """

    query: Leaf
    """The index query, or `NOTHING` when the search can match no item."""
    residuals: list[Residual] = field(default_factory=list)
    """Filters the indexes can't express, each a predicate on an item's attributes
    (its stored STAC JSON): an `intersects` geometry's exact test, `query` operators
    on unindexed properties."""

    @property
    def matches_nothing(self) -> bool:
        """Whether the search can match no item (`query` is `NOTHING`)."""
        return isinstance(self.query, Nothing)

    @property
    def index_only(self) -> bool:
        """Whether the indexes answer the whole search, with no Python filter: a
        ``count`` query on `query` is then the number of matches."""
        return not self.residuals

    def keep(self, attrs: dict[str, Any]) -> bool:
        """Whether an item with attributes `attrs`, returned by `query`, matches."""
        return all(r(attrs) for r in self.residuals)


def compile_search(
    property_indexes: Mapping[str, tuple[str, str]],
    *,
    ids: Any = None,
    collections: Any = None,
    bbox: Any = None,
    intersects: Any = None,
    datetime: Any = None,
    query: Any = None,
    has_intervals: bool = True,
) -> Plan:
    """Compile STAC item-search parameters to a `Plan`.

    This is what `Catalog.search` runs; it is public so that servers (a STAC API, a
    CMR-style API) can compile requests and run them with their own paging. It reads
    nothing: the same parameters always give the same plan.

    Parameters
    ----------
    property_indexes
        Indexed item properties, ``{name: (index name, value type)}``, as
        `Catalog.property_indexes` gives them. A ``query`` operator on one of them is
        answered by its index, on any other property by a Python filter.
    ids, collections, bbox, intersects, datetime, query
        As in `Catalog.search`; omitted (``None``) parameters don't constrain the
        search.
    has_intervals
        Whether items may have a ``start_datetime`` and ``end_datetime``. A
        `datetime` search is ``Range(stac:datetime) | (Range(stac:start_datetime) &
        Range(stac:end_datetime))``; with ``False`` it is only the first range, a
        cheaper query that gives the same result when those two indexes are empty
        (`Catalog.has_intervals` tells).

    Raises
    ------
    ValueError, TypeError
        A malformed parameter.
    ImportError
        `intersects` without shapely installed.
    """
    parts: list[Leaf] = []
    residuals: list[Residual] = []
    if bbox is not None and intersects is not None:
        raise ValueError("bbox and intersects can't be used together")
    if ids is not None:
        parts.append(_or_eq(ID_INDEX, _strings(ids, "ids")))
    if collections is not None:
        parts.append(_or_eq(COLLECTION_INDEX, _strings(collections, "collections")))
    if bbox is not None:
        parts.append(ic.Intersects(BBOX_INDEX, _bbox(bbox)))
    if intersects is not None:
        try:
            import shapely
            import shapely.geometry
        except ImportError as e:
            raise ImportError(
                "intersects needs shapely for the exact geometry test "
                "(pip install 'icechunk-stac[shapely]'); use bbox for a box search"
            ) from e
        geom = shapely.geometry.shape(_geometry(intersects))
        if geom.is_empty:
            raise ValueError("intersects: empty geometry")
        shapely.prepare(geom)
        parts.append(ic.Intersects(BBOX_INDEX, list(geom.bounds)))

        def exact(attrs: dict[str, Any]) -> bool:
            g = attrs.get("geometry")
            return g is not None and bool(geom.intersects(shapely.geometry.shape(g)))

        residuals.append(exact)
    if datetime is not None:
        lo, hi = parse_interval(datetime)
        lo_s = None if lo is None else format_ns(lo)
        hi_s = None if hi is None else format_ns(hi + 1)  # closed end, half-open Range
        # an instant in the interval, or a [start, end] range overlapping it
        instant: ic.Query = ic.Range(DATETIME_INDEX, lo_s, hi_s)
        if has_intervals:
            instant = instant | (
                ic.Range(START_INDEX, None, hi_s) & ic.Range(END_INDEX, lo_s, None)
            )
        parts.append(instant)
    if query is not None:
        for name, op, value in check_query(query):
            leaf = None
            if name in property_indexes:
                index, value_type = property_indexes[name]
                leaf = index_leaf(index, value_type, op, value)
            if leaf is not None:
                parts.append(leaf)
            else:
                residuals.append(_on_properties(python_predicate(name, op, value)))
    return Plan(_and(parts), residuals)


class ItemSearch:
    """The result of `Catalog.search`, mirroring ``pystac_client.ItemSearch``.

    Nothing is read until a method is called. Every call runs against the snapshot the
    catalog was on when `search` was called. Items come in node-key order (by
    collection, then partition, then id under the default layout), not sorted by
    datetime.
    """

    def __init__(
        self,
        catalog: "Catalog",
        plan: Plan,
        *,
        limit: int,
        max_items: int | None,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must not be negative")
        self._catalog = catalog
        self._session = catalog.session
        self._root = catalog.root
        self._plan = plan
        self.limit = limit
        self.max_items = max_items

    @property
    def plan(self) -> Plan:
        """The compiled search."""
        return self._plan

    @property
    def index_query(self) -> ic.Query | None:
        """The index query the search runs (``None`` if it matches nothing)."""
        q = self._plan.query
        return None if isinstance(q, Nothing) else q

    @property
    def index_only(self) -> bool:
        """Whether the indexes answer the whole search, with no filter in Python."""
        return self._plan.index_only

    def _matches(
        self, after: str | None, batch: int, cap: int | None = None
    ) -> Iterator[Record]:
        """The matching records after node path `after` (from the start if ``None``),
        in node-key order.

        Records are read `batch` at a time with ``after`` paging, the batch doubling
        up to `SCAN_BATCH` while the reader keeps reading. `cap` is the most records
        the reader will take: without a Python filter, no more are read.
        """
        q = self._plan.query
        if isinstance(q, Nothing) or cap == 0:
            return
        index_only = self._plan.index_only
        while True:
            n = batch if cap is None or not index_only else min(batch, cap)
            recs = self._session.query(q, "records", limit=n, after=after)
            for r in recs:
                if index_only or self._plan.keep(r[1]["attributes"]):
                    yield r
            if len(recs) < n:
                return
            after = recs[-1][0]
            if cap is not None and index_only:
                cap -= n
                if cap <= 0:
                    return
            batch = max(batch, min(2 * batch, SCAN_BATCH))

    def _record_pages(self) -> Iterator[list[Record]]:
        """Pages of `limit` records (the last one shorter), at most `max_items`.

        Records are read in batches of `FETCH` (or `limit`, if larger) doubling up to
        `SCAN_BATCH`: an index query costs about as much for a short page as for a
        long one (see `FETCH`).
        """
        recs = self._matches(None, max(self.limit, FETCH), self.max_items)
        if self.max_items is not None:
            recs = itertools.islice(recs, self.max_items)
        while page := list(itertools.islice(recs, self.limit)):
            yield page

    def _page(
        self, limit: int | None, after: str | None
    ) -> tuple[list[Record], str | None]:
        limit = self.limit if limit is None else limit
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if after is not None and (
            not isinstance(after, str) or not after.startswith("/")
        ):
            raise ValueError(f"not a page token: {after!r}")
        # one record past the page tells whether another page follows
        batch = limit + 1 if self._plan.index_only else max(limit + 1, FETCH)
        recs = list(itertools.islice(self._matches(after, batch, limit + 1), limit + 1))
        if len(recs) > limit:
            recs = recs[:limit]
            return recs, recs[-1][0]
        return recs, None

    def page(
        self, limit: int | None = None, after: str | None = None
    ) -> ItemPage[pystac.Item]:
        """One page of at most `limit` items (the search's `limit` by default), those
        following the item whose node path is `after`, from the start if ``None``.

        This is stateless paging for servers: the page's `ItemPage.next` token is
        the node path of its last item when more items follow (``None`` otherwise),
        and passing it as `after`, in this process or another, gives the next page.
        A token is a position in node-key order, so it stays valid across snapshots,
        but pages read from different snapshots may miss or repeat items that were
        added, moved or deleted in between: pin the snapshot for consistent paging.

        A page is full unless it is the last: with Python filters (`index_only` is
        false), it may take several index reads to fill. `max_items` isn't applied:
        a token carries no count, so the caller caps the total.
        """
        recs, nxt = self._page(limit, after)
        return ItemPage([self._item(r) for r in recs], [r[0] for r in recs], nxt)

    def page_as_dicts(
        self,
        limit: int | None = None,
        after: str | None = None,
        *,
        asset_href: AssetHref | None = None,
    ) -> ItemPage[dict[str, Any]]:
        """`page`, with the items as STAC JSON dicts, their assets rewritten by
        `asset_href` (see `icechunk_stac.assets`)."""
        recs, nxt = self._page(limit, after)
        items = [self._dict(r, asset_href) for r in recs]
        return ItemPage(items, [r[0] for r in recs], nxt)

    def _item(self, rec: Record) -> pystac.Item:
        return pystac.Item.from_dict(
            self._dict(rec), root=self._root, migrate=False, preserve_dict=False
        )

    @staticmethod
    def _dict(rec: Record, asset_href: AssetHref | None = None) -> dict[str, Any]:
        path, doc = rec
        return publish_assets(path, stac_dict(path, doc["attributes"]), asset_href)

    def matched(self) -> int:
        """The number of matching items, ignoring `max_items`.

        A count query when the indexes answer the whole search (`index_only`);
        otherwise every candidate is read and filtered.
        """
        q = self._plan.query
        if isinstance(q, Nothing):
            return 0
        if self.index_only:
            return self._session.query(q, "count")
        return sum(1 for _ in self._matches(None, SCAN_BATCH))

    def pages(self) -> Iterator[pystac.ItemCollection]:
        """Pages of at most `limit` items, read lazily."""
        for page in self._record_pages():
            yield pystac.ItemCollection([self._item(r) for r in page], clone_items=False)

    def pages_as_dicts(
        self, *, asset_href: AssetHref | None = None
    ) -> Iterator[dict[str, Any]]:
        """Pages as GeoJSON FeatureCollection dicts, assets rewritten by
        `asset_href`."""
        for page in self._record_pages():
            features = [self._dict(r, asset_href) for r in page]
            yield {"type": "FeatureCollection", "features": features}

    def items(self) -> Iterator[pystac.Item]:
        """The matching items, at most `max_items`."""
        for page in self._record_pages():
            for r in page:
                yield self._item(r)

    def items_as_dicts(
        self, *, asset_href: AssetHref | None = None
    ) -> Iterator[dict[str, Any]]:
        """The matching items as STAC JSON dicts, assets rewritten by `asset_href`
        (see `icechunk_stac.assets`)."""
        for page in self._record_pages():
            for r in page:
                yield self._dict(r, asset_href)

    def item_collection(self) -> pystac.ItemCollection:
        """All matching items (at most `max_items`) in one collection."""
        return pystac.ItemCollection(list(self.items()), clone_items=False)

    def item_collection_as_dict(
        self, *, asset_href: AssetHref | None = None
    ) -> dict[str, Any]:
        """All matching items as one FeatureCollection dict, assets rewritten by
        `asset_href`."""
        features = list(self.items_as_dicts(asset_href=asset_href))
        return {"type": "FeatureCollection", "features": features}

    def paths(self) -> list[str]:
        """The node paths of the matching items (at most `max_items`).

        Without a Python filter, this is one index query that reads no item."""
        q = self._plan.query
        if not self.index_only or isinstance(q, Nothing):
            return [p for page in self._record_pages() for p, _ in page]
        return self._session.query(q, limit=self.max_items)

    def __repr__(self) -> str:
        q = self._plan.query
        idx = "NOTHING" if isinstance(q, Nothing) else q.to_json()
        return (
            f"<ItemSearch index={idx} python_filters={len(self._plan.residuals)} "
            f"limit={self.limit} max_items={self.max_items}>"
        )
