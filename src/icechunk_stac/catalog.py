"""A STAC catalog stored in an Icechunk 3 repository.

The root group's attributes are the Catalog JSON, group ``/{collection}`` holds a
Collection, and an item is the group ``/{collection}/{partition}/{id}`` whose
attributes are the Item JSON without ``links`` (rebuilt on read). Assets backed by
data are Zarr arrays inside the item group.
"""

import asyncio
import datetime
import math
from collections.abc import Callable, Iterable, Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Any, NoReturn, Self, TypeGuard, cast

import icechunk as ic
import numpy as np
import pystac
import zarr
from icechunk.query import ValueType
from zarr.core.sync import sync

from icechunk_stac._layout import (
    BBOX_INDEX,
    BUILTIN_PROPERTY_INDEXES,
    COLLECTION_INDEX,
    DATETIME_INDEX,
    END_INDEX,
    FEATURE_WHERE,
    ID_INDEX,
    PROPERTY_INDEX_PREFIX,
    START_INDEX,
    ZARR_MEDIA_TYPE,
    IcechunkStacIO,
    as_buffer,
    check_name,
    group_document,
    json_pointer,
    metadata_key,
    read_attrs,
    stac_dict,
    stored_dict,
)
from icechunk_stac.assets import AssetHref, publish_assets
from icechunk_stac.search import ItemSearch, compile_search

if TYPE_CHECKING:
    import xarray as xr

__all__ = ["DEFAULT_PARTITION", "Catalog", "Partition", "Transaction"]

type Partition = str | Callable[[pystac.Item], str]
DEFAULT_PARTITION = "%Y/%m/%d"
# value type of each built-in index
BUILTIN_INDEXES: dict[str, tuple[ValueType, str, list[dict[str, Any]] | None]] = {
    ID_INDEX: ("string", "/id", None),
    COLLECTION_INDEX: ("string", "/collection", None),
    DATETIME_INDEX: ("timestamp", "/properties/datetime", None),
    START_INDEX: ("timestamp", "/properties/start_datetime", None),
    END_INDEX: ("timestamp", "/properties/end_datetime", None),
    BBOX_INDEX: ("int64", "/bbox", [{"xz2": {}}]),
}
VALUE_TYPES = ("int64", "float64", "timestamp", "bool", "string")
# buffered group metadata writes are sent this many at a time
WRITE_BATCH = 2000


class Catalog:
    """A STAC catalog in an Icechunk 3 repository, read at one snapshot.

    Create one with `Catalog.create`, open one with `Catalog.open`, or wrap a session
    you hold with `Catalog.from_session`. Searches see the snapshot the catalog is on
    (`session`); a `transaction` on the catalog's branch moves the catalog to the new
    commit. Writing needs the repository (`repo`).
    """

    repo: ic.Repository | None
    """The repository, ``None`` for a read-only catalog made by `from_session`."""

    def __init__(
        self,
        repo: ic.Repository | None,
        session: ic.Session,
        *,
        branch: str | None,
        partition: Partition = DEFAULT_PARTITION,
    ) -> None:
        """Use `Catalog.open`, `Catalog.create` or `Catalog.from_session`."""
        self.repo = repo
        self.branch = branch
        self.partition = partition
        self._stac_io = IcechunkStacIO(self)
        self._set_session(session)

    def _set_session(self, session: ic.Session) -> None:
        attrs = read_attrs(session.store, "/")
        if attrs is None or attrs.get("type") != "Catalog":
            raise ValueError("the repository's root group is not a STAC Catalog")
        indexes = {d.name: d for d in session.list_indexes()}
        missing = [name for name in BUILTIN_INDEXES if name not in indexes]
        if missing:
            raise ValueError(f"the catalog is missing its indexes {missing}")
        self.session = session
        self._attrs = attrs
        self._has_intervals: bool | None = None
        prop_indexes: dict[str, tuple[str, str]] = {
            name: (index, "timestamp") for name, index in BUILTIN_PROPERTY_INDEXES.items()
        }
        for name, d in indexes.items():
            if name.startswith(PROPERTY_INDEX_PREFIX) and isinstance(
                d, ic.IndexDefinition
            ):
                prop = name.removeprefix(PROPERTY_INDEX_PREFIX)
                prop_indexes[prop] = (name, d.value_type)
        self._property_indexes = prop_indexes
        root = pystac.Catalog.from_dict(
            stac_dict("/", attrs), migrate=False, preserve_dict=False
        )
        root._stac_io = self._stac_io
        root.catalog_type = pystac.CatalogType.ABSOLUTE_PUBLISHED
        root.set_root(root)
        self.root = root

    @classmethod
    def create(
        cls,
        repo: ic.Repository,
        *,
        id: str,
        description: str,
        title: str | None = None,
        property_indexes: Mapping[str, ValueType] | None = None,
        branch: str = "main",
        partition: Partition = DEFAULT_PARTITION,
        message: str = "Create STAC catalog",
    ) -> Self:
        """Make the repository's root group a STAC Catalog, create its indexes, and
        commit.

        Parameters
        ----------
        repo
            A spec version 3 repository whose root group isn't a catalog yet.
        id, description, title
            The Catalog's fields.
        property_indexes
            Item properties to index, ``{name: value_type}`` with a value type of
            ``"int64"``, ``"float64"``, ``"timestamp"``, ``"bool"`` or ``"string"``,
            e.g. ``{"eo:cloud_cover": "float64", "platform": "string"}``. ``query``
            operators on them are answered by the index ``stac:prop:{name}``.
            ``datetime``, ``start_datetime`` and ``end_datetime`` are always indexed.
        branch
            The branch to commit to and to open the catalog on.
        partition
            See `Catalog.open`.
        message
            The commit message.
        """
        session = repo.writable_session(branch)
        existing = read_attrs(session.store, "/")
        if existing is not None and existing.get("type") == "Catalog":
            raise ValueError("the repository already holds a STAC catalog")
        catalog = pystac.Catalog(id=id, description=description, title=title)
        sync(
            session.store.set(
                "zarr.json", as_buffer(group_document(stored_dict(catalog)))
            )
        )
        for name, (value_type, selector, transforms) in BUILTIN_INDEXES.items():
            session.create_index(
                name, value_type, selector, where=FEATURE_WHERE, transforms=transforms
            )
        for prop, value_type in (property_indexes or {}).items():
            if prop in BUILTIN_PROPERTY_INDEXES:
                raise ValueError(f"property {prop!r} is always indexed")
            if value_type not in VALUE_TYPES:
                raise ValueError(
                    f"property {prop!r}: value type {value_type!r} is not one of "
                    + ", ".join(VALUE_TYPES)
                )
            session.create_index(
                PROPERTY_INDEX_PREFIX + prop,
                value_type,
                json_pointer("properties", prop),
                where=FEATURE_WHERE,
            )
        session.commit(message)
        return cls.open(repo, branch=branch, partition=partition)

    @classmethod
    def open(
        cls,
        repo: ic.Repository,
        *,
        branch: str | None = None,
        tag: str | None = None,
        snapshot_id: str | None = None,
        partition: Partition = DEFAULT_PARTITION,
    ) -> Self:
        """Open the catalog of a repository at a branch (``"main"`` by default), tag
        or snapshot.

        Parameters
        ----------
        partition
            How transactions place items: the path segments between the collection
            and the item id. A `strftime` format applied to the item's ``datetime``
            (or ``start_datetime``), ``"%Y/%m/%d"`` by default, or a function of the
            `pystac.Item`. Reads don't depend on it.
        """
        if branch is None and tag is None and snapshot_id is None:
            branch = "main"
        session = repo.readonly_session(branch=branch, tag=tag, snapshot_id=snapshot_id)
        return cls(repo, session, branch=branch, partition=partition)

    @classmethod
    def from_session(
        cls,
        session: ic.Session,
        *,
        repo: ic.Repository | None = None,
        branch: str | None = None,
        partition: Partition = DEFAULT_PARTITION,
    ) -> Self:
        """The catalog in a session you already hold, without opening another.

        For servers that read from one read-only session pinned to a snapshot (and
        share it between requests): every read and search sees that snapshot.

        Parameters
        ----------
        session
            A session on a snapshot whose root group is a STAC catalog, normally a
            read-only one. Searches go through the indexes, which don't see a
            writable session's uncommitted changes.
        repo
            The session's repository. Without it the catalog is read-only:
            `transaction` raises a `ValueError`.
        branch
            The branch `transaction` writes to by default (it is not taken from the
            session). After a commit to it, the catalog moves to the branch's new
            head, as with `Catalog.open`.
        partition
            See `Catalog.open`.
        """
        return cls(repo, session, branch=branch, partition=partition)

    # -- reading ---------------------------------------------------------------------

    @property
    def id(self) -> str:
        """The catalog id."""
        return str(self._attrs["id"])

    @property
    def description(self) -> str:
        """The catalog description."""
        return str(self._attrs.get("description", ""))

    @property
    def title(self) -> str | None:
        """The catalog title."""
        return self._attrs.get("title")

    @property
    def property_indexes(self) -> dict[str, tuple[str, str]]:
        """Indexed item properties: ``{name: (index name, value type)}``."""
        return dict(self._property_indexes)

    @property
    def has_intervals(self) -> bool:
        """Whether any item may have a ``start_datetime`` and ``end_datetime``.

        ``False`` when the snapshot's ``stac:start_datetime`` or ``stac:end_datetime``
        index has never had an entry (from `ic.Session.index_stats`); searches by
        ``datetime`` then query only ``stac:datetime``. Read once per snapshot;
        ``True`` whenever the statistics don't say.
        """
        if self._has_intervals is None:
            self._has_intervals = _has_intervals(self.session)
        return self._has_intervals

    def to_dict(self) -> dict[str, Any]:
        """The Catalog JSON."""
        return stac_dict("/", self._attrs)

    def get_collections(self) -> list[pystac.Collection]:
        """The catalog's collections, by id."""
        root = zarr.open_group(self.session.store, mode="r")
        return [
            c
            for name in sorted(root.group_keys())
            if (c := self.get_collection(name, missing_ok=True)) is not None
        ]

    def get_collection_dicts(self) -> list[dict[str, Any]]:
        """`get_collections` as STAC JSON dicts, read without pystac."""
        root = zarr.open_group(self.session.store, mode="r")
        return [
            d
            for name in sorted(root.group_keys())
            if (d := self.get_collection_dict(name)) is not None
        ]

    def get_collection_dict(self, collection_id: str) -> dict[str, Any] | None:
        """The Collection JSON of `collection_id`, ``None`` if there is none."""
        check_name(collection_id, "collection id")
        attrs = read_attrs(self.session.store, "/" + collection_id)
        if attrs is None or attrs.get("type") != "Collection":
            return None
        return stac_dict("/" + collection_id, attrs)

    def get_collection(
        self, collection_id: str, *, missing_ok: bool = False
    ) -> pystac.Collection | None:
        """The collection `collection_id`; a `KeyError` if there is none, or ``None``
        with ``missing_ok``."""
        check_name(collection_id, "collection id")
        attrs = read_attrs(self.session.store, "/" + collection_id)
        if attrs is None or attrs.get("type") != "Collection":
            if missing_ok:
                return None
            raise KeyError(f"no collection {collection_id!r}")
        return pystac.Collection.from_dict(
            stac_dict("/" + collection_id, attrs),
            root=self.root,
            migrate=False,
            preserve_dict=False,
        )

    def _item_path(self, item_id: str, collection: str | None) -> str | None:
        q: ic.Query = ic.Eq(ID_INDEX, item_id)
        if collection is not None:
            q = q & ic.Eq(COLLECTION_INDEX, collection)
        paths = self.session.query(q, limit=1)
        return paths[0] if paths else None

    def get_item(self, item_id: str, collection: str | None = None) -> pystac.Item | None:
        """The item `item_id` (in `collection`, if given), ``None`` if there is none.

        Without a collection, ids aren't unique across collections: the first match in
        node-key order is returned.
        """
        q: ic.Query = ic.Eq(ID_INDEX, item_id)
        if collection is not None:
            q = q & ic.Eq(COLLECTION_INDEX, collection)
        recs = self.session.query(q, "records", limit=1)
        if not recs:
            return None
        path, doc = recs[0]
        return pystac.Item.from_dict(
            stac_dict(path, doc["attributes"]),
            root=self.root,
            migrate=False,
            preserve_dict=False,
        )

    def get_item_dict(
        self,
        item_id: str,
        collection: str | None = None,
        *,
        asset_href: AssetHref | None = None,
    ) -> dict[str, Any] | None:
        """`get_item` as the STAC JSON dict, its assets rewritten by `asset_href`
        (see `icechunk_stac.assets`); ``None`` if there is no such item."""
        q: ic.Query = ic.Eq(ID_INDEX, item_id)
        if collection is not None:
            q = q & ic.Eq(COLLECTION_INDEX, collection)
        recs = self.session.query(q, "records", limit=1)
        if not recs:
            return None
        path, doc = recs[0]
        return publish_assets(path, stac_dict(path, doc["attributes"]), asset_href)

    def search(
        self,
        *,
        ids: str | Iterable[str] | None = None,
        collections: str | Iterable[str | pystac.Collection] | None = None,
        bbox: str | Iterable[float] | None = None,
        intersects: Mapping[str, Any] | Any | None = None,
        datetime: str | datetime.datetime | tuple[Any, Any] | None = None,
        query: Mapping[str, Mapping[str, Any]] | None = None,
        limit: int = 100,
        max_items: int | None = None,
    ) -> ItemSearch:
        """Search the catalog's items, like ``pystac_client.Client.search``.

        Parameters
        ----------
        ids, collections
            Items with one of these ids, in one of these collections.
        bbox
            ``[west, south, east, north]`` (or 6 numbers with heights): items whose
            bbox intersects it, closed on every side; ``west > east`` crosses the
            antimeridian.
        intersects
            A GeoJSON geometry, or an object with ``__geo_interface__``: items whose
            geometry intersects it. The bbox index gives the candidates, then shapely
            tests the geometries (shapely is required). Not with `bbox`.
        datetime
            An instant or a closed interval: ``"a/b"``, ``"../b"``, ``"a/.."``,
            `datetime` objects (naive means UTC), 2-tuples with ``None`` for an open
            end, and partial dates (``"2024-06"``) for whole periods. Items whose
            ``datetime`` is in it, or whose ``[start_datetime, end_datetime]``
            overlaps it.
        query
            The query extension: ``{"eo:cloud_cover": {"lt": 10}}`` with ``eq``,
            ``neq``, ``lt``, ``lte``, ``gt``, ``gte``, ``in``. Operators on indexed
            properties are answered by the index; others are filtered in Python.
        limit
            Page size: items read per index query.
        max_items
            The most items to return, all by default.
        """
        plan = compile_search(
            self._property_indexes,
            ids=ids,
            collections=collections,
            bbox=bbox,
            intersects=intersects,
            datetime=datetime,
            query=query,
            has_intervals=self.has_intervals,
        )
        return ItemSearch(self, plan, limit=limit, max_items=max_items)

    def item_path(self, item: pystac.Item | str, collection: str | None = None) -> str:
        """The node path of an item (an item or an id) in this catalog's snapshot."""
        item_id = item.id if isinstance(item, pystac.Item) else item
        if isinstance(item, pystac.Item):
            collection = item.collection_id
        path = self._item_path(item_id, collection)
        if path is None:
            raise KeyError(f"no item {item_id!r}")
        return path

    def open_dataset(
        self, item: pystac.Item | str, collection: str | None = None, **kwargs: Any
    ) -> "xr.Dataset":
        """The Zarr arrays of an item's group as an xarray Dataset (lazily loaded).

        `kwargs` go to `xarray.open_zarr`. The item's STAC JSON (the group's
        attributes) is not copied into the Dataset's attributes.
        """
        import xarray as xr

        path = self.item_path(item, collection)
        group = zarr.open_group(self.session.store, path=path.lstrip("/"), mode="r")
        if not any(True for _ in group.array_keys()):
            raise ValueError(f"item {path!r} has no data arrays")
        kwargs.setdefault("chunks", None)
        ds = xr.open_zarr(
            self.session.store,
            group=path.lstrip("/"),
            consolidated=False,
            zarr_format=3,
            **kwargs,
        )
        ds.attrs = {}
        return cast("xr.Dataset", ds)

    # -- writing ---------------------------------------------------------------------

    def transaction(self, branch: str | None = None, *, message: str) -> "Transaction":
        """A context manager writing to `branch` (the catalog's branch by default) and
        committing on a normal exit; an exception discards the changes."""
        self._writable_repo()
        branch = branch or self.branch
        if branch is None:
            raise ValueError("the catalog is not on a branch: pass one")
        return Transaction(self, branch, message)

    def _writable_repo(self) -> ic.Repository:
        if self.repo is None:
            raise ValueError(
                "the catalog has no repository to write to: it was made from a "
                "session alone; pass repo= to Catalog.from_session"
            )
        return self.repo

    def _committed(self, branch: str) -> None:
        if branch == self.branch:
            self._set_session(self._writable_repo().readonly_session(branch))

    def __repr__(self) -> str:
        where = self.branch or self.session.snapshot_id
        return f"<icechunk_stac.Catalog id={self.id!r} at {where!r}>"


def _index_may_have_entries(stats: Mapping[str, Any]) -> bool:
    """Whether an index in `ic.Session.index_stats` may hold entries: ``True`` unless
    its tree and every delta are known to be empty."""
    if stats.get("unsupported") or not isinstance(stats.get("entries"), int):
        return True
    if stats["entries"] > 0:
        return True
    return any(
        d.get("puts", 1) > 0 or d.get("entries", 1) > 0 for d in stats.get("deltas", [])
    )


def _has_intervals(session: ic.Session) -> bool:
    """Whether items of the session's snapshot may have start and end datetimes."""
    try:
        stats = {s["name"]: s for s in session.index_stats()["indexes"]}
    except (ic.IcechunkError, KeyError, TypeError):  # an optimization: assume intervals
        return True
    return all(
        name not in stats or _index_may_have_entries(stats[name])
        for name in (START_INDEX, END_INDEX)
    )


def _is_dataset(data: object) -> "TypeGuard[xr.Dataset]":
    """Whether `data` is an xarray Dataset, without importing xarray."""
    return type(data).__name__ == "Dataset" and hasattr(data, "data_vars")


def _check_bbox(item: pystac.Item) -> None:
    b = item.bbox
    ok = (
        isinstance(b, (list, tuple))
        and len(b) in (4, 6)
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in b
        )
    )
    if not ok:
        raise ValueError(f"item {item.id!r}: bbox must be 4 or 6 finite numbers: {b!r}")
    assert b is not None
    south, north = (b[1], b[3]) if len(b) == 4 else (b[1], b[4])
    if south > north:
        raise ValueError(f"item {item.id!r}: bbox south {south} is above north {north}")


def _is_finite_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_collection(collection_id: str, d: Mapping[str, Any]) -> None:
    """Cheap structural checks of a Collection's JSON (no JSON schema)."""

    def fail(msg: str) -> NoReturn:
        raise ValueError(f"collection {collection_id!r}: {msg}")

    extent = d.get("extent")
    if not isinstance(extent, Mapping):
        fail("needs an extent")
    bboxes = (extent.get("spatial") or {}).get("bbox")
    if (
        not isinstance(bboxes, list)
        or not bboxes
        or not all(
            isinstance(b, list) and len(b) in (4, 6) and all(map(_is_finite_number, b))
            for b in bboxes
        )
    ):
        fail(f"extent.spatial.bbox must be a list of 4 or 6 finite numbers: {bboxes!r}")
    intervals = (extent.get("temporal") or {}).get("interval")
    if (
        not isinstance(intervals, list)
        or not intervals
        or not all(
            isinstance(i, list)
            and len(i) == 2
            and all(t is None or isinstance(t, str) for t in i)
            for i in intervals
        )
    ):
        fail(
            "extent.temporal.interval must be a list of [start, end] datetimes or "
            f"nulls: {intervals!r}"
        )
    if not isinstance(d.get("license"), str):
        fail(f"license must be a string: {d.get('license')!r}")
    item_assets = d.get("item_assets")
    if item_assets is None:
        return
    if not isinstance(item_assets, Mapping):
        fail("item_assets must be an object of asset definitions")
    for key, asset in item_assets.items():
        if not isinstance(asset, Mapping):
            fail(f"item_assets[{key!r}] must be an object")
        if "href" in asset:
            fail(
                f"item_assets[{key!r}] has an href, which the item-assets extension "
                "forbids: item_assets describe assets, items give their hrefs"
            )


def _item_time(item: pystac.Item) -> datetime.datetime:
    t = item.datetime or item.common_metadata.start_datetime
    if t is None:
        raise ValueError(
            f"item {item.id!r}: needs a datetime, or a start_datetime and end_datetime"
        )
    return t


class Transaction:
    """Writes to a catalog in one writable session, committed on exit.

    Item group metadata is buffered and written in concurrent batches, without zarr's
    group API (which reads before writing): an item without data costs no read.
    """

    def __init__(self, catalog: Catalog, branch: str, message: str) -> None:
        self.catalog = catalog
        self.branch = branch
        self.message = message
        self.session: ic.Session = catalog._writable_repo().writable_session(branch)
        self.snapshot_id: str | None = None
        self._store = self.session.store
        self._pending: dict[str, bytes] = {}
        self._groups: set[str] = set()  # group paths known to exist
        self._parents: set[str] = set()  # groups to create at the next flush if missing
        self._collections = {
            c.id
            for c in Catalog(catalog.repo, self.session, branch=None).get_collections()
        }
        self._groups.update("/" + c for c in self._collections)
        # (collection, id) -> path of items written by this transaction
        self._written: dict[tuple[str, str], str] = {}
        self._added: set[tuple[str, str]] = set()  # written by add_item
        self._removed: set[str] = set()  # base snapshot paths deleted
        self._done = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.commit()
        elif not self._done:
            self.session.discard_changes()
            self._done = True

    # -- metadata writes ------------------------------------------------------------

    def _put(self, path: str, attrs: dict[str, Any]) -> None:
        self._pending[metadata_key(path)] = group_document(attrs)
        if len(self._pending) >= WRITE_BATCH:
            self._flush()

    def _flush(self) -> None:
        """Write the buffered group metadata, and the parent groups that don't exist
        yet, concurrently."""
        if not self._pending and not self._parents:
            return
        writes, self._pending = self._pending, {}
        parents, self._parents = sorted(self._parents), set()

        async def put_all() -> None:
            exist = await asyncio.gather(
                *(self._store.exists(metadata_key(p)) for p in parents)
            )
            for p, e in zip(parents, exist, strict=True):
                if not e:
                    writes.setdefault(metadata_key(p), group_document({}))
            await asyncio.gather(
                *(self._store.set(k, as_buffer(v)) for k, v in writes.items())
            )

        sync(put_all())
        self._groups.update(parents)

    def _ensure_group(self, path: str) -> None:
        """Have the group at `path` and its parents created, if they don't exist, by
        the next flush."""
        while path != "/" and path not in self._groups and path not in self._parents:
            self._parents.add(path)
            path = path.rsplit("/", 1)[0] or "/"

    # -- collections ----------------------------------------------------------------

    def add_collection(self, collection: pystac.Collection) -> None:
        """Add a collection; a `ValueError` if it exists."""
        if collection.id in self._collections:
            raise ValueError(
                f"collection {collection.id!r} exists: use update_collection"
            )
        self.update_collection(collection)

    def update_collection(self, collection: pystac.Collection) -> None:
        """Add or replace a collection's JSON (its items are untouched).

        The collection is checked first (`add_collection` too): a ``ValueError`` if
        it has no valid ``extent`` (a spatial bbox of 4 or 6 finite numbers and a
        temporal interval of two datetimes or nulls), a ``license`` that isn't a
        string, or an ``item_assets`` entry with an ``href``, which the item-assets
        extension forbids. There is no JSON-schema validation.
        """
        check_name(collection.id, "collection id")
        d = stored_dict(collection)
        _check_collection(collection.id, d)
        self._put("/" + collection.id, d)
        self._collections.add(collection.id)
        self._groups.add("/" + collection.id)

    # -- items ----------------------------------------------------------------------

    def path(self, item: pystac.Item) -> str:
        """The node path of `item` under the catalog's partition."""
        partition = self.catalog.partition
        if callable(partition):
            part = partition(item)
        else:
            part = _item_time(item).strftime(partition)
        segments = [s for s in part.split("/") if s]
        for s in segments:
            check_name(s, f"item {item.id!r}: partition segment")
        assert item.collection_id is not None
        return "/" + "/".join([item.collection_id, *segments, item.id])

    def _validate(self, item: pystac.Item) -> str:
        check_name(item.id, "item id")
        if item.collection_id is None:
            raise ValueError(f"item {item.id!r} has no collection")
        if item.collection_id not in self._collections:
            raise ValueError(
                f"item {item.id!r}: collection {item.collection_id!r} does not exist"
            )
        _check_bbox(item)
        _item_time(item)
        start = item.common_metadata.start_datetime
        end = item.common_metadata.end_datetime
        if item.datetime is None and (start is None or end is None):
            raise ValueError(
                f"item {item.id!r}: needs a datetime, or a start_datetime and end_datetime"
            )
        if start is not None and end is not None and start > end:
            raise ValueError(f"item {item.id!r}: start_datetime is after end_datetime")
        return self.path(item)

    def _write(
        self,
        item: pystac.Item,
        path: str,
        data: "xr.Dataset | Mapping[str, np.ndarray] | None",
    ) -> None:
        d = stored_dict(item)
        if data is not None:
            self._flush()
            names = self._write_data(path, data)
            assets = dict(d.get("assets") or {})
            for name in names:
                assets[name] = {"href": name, "type": ZARR_MEDIA_TYPE, "roles": ["data"]}
            d["assets"] = assets
            self._groups.add(path)
        else:
            self._ensure_group(path.rsplit("/", 1)[0])
        self._put(path, d)
        assert item.collection_id is not None
        self._written[(item.collection_id, item.id)] = path

    def _write_data(
        self, path: str, data: "xr.Dataset | Mapping[str, np.ndarray]"
    ) -> list[str]:
        """Write data as arrays of the group at `path`; the names of the assets."""
        if _is_dataset(data):
            from icechunk.xarray import to_icechunk

            to_icechunk(data, self.session, group=path.lstrip("/"), mode="w")
            return [str(name) for name in data.data_vars]
        arrays = cast(Mapping[str, np.ndarray], data)
        for name, values in arrays.items():
            check_name(name, "array name")
            arr = np.asarray(values)
            zarr.create_array(
                self._store,
                name=f"{path.lstrip('/')}/{name}",
                data=arr,
                dimension_names=[f"dim_{i}" for i in range(arr.ndim)],
                zarr_format=3,
                overwrite=True,
            )
        return list(arrays)

    def add_item(
        self,
        item: pystac.Item,
        data: "xr.Dataset | Mapping[str, np.ndarray] | None" = None,
    ) -> str:
        """Add an item; returns its node path.

        The item needs an id, an existing collection, a bbox, and a datetime or a
        start_datetime and end_datetime. `data` (an xarray Dataset, or arrays by
        name) is written as Zarr arrays in the item group, each data variable getting
        a ``data`` asset whose href is the array's path relative to the item.

        An item that already exists (in this transaction, or in the committed
        catalog, in the same collection) is an error raised at commit; use
        `update_item` to replace one.
        """
        path = self._validate(item)
        assert item.collection_id is not None
        key = (item.collection_id, item.id)
        if key in self._written:
            raise ValueError(f"item {item.id!r} was already written in this transaction")
        self._write(item, path, data)
        self._added.add(key)
        return path

    def _find(self, item_id: str, collection: str) -> str:
        """The path of an existing item, as this transaction left it."""
        if (collection, item_id) in self._written:
            return self._written[(collection, item_id)]
        q = ic.Eq(ID_INDEX, item_id) & ic.Eq(COLLECTION_INDEX, collection)
        paths = [p for p in self.session.query(q) if p not in self._removed]
        if not paths:
            raise KeyError(f"no item {item_id!r} in collection {collection!r}")
        return paths[0]

    def _delete_group(self, path: str) -> None:
        self._flush()
        sync(self._store.delete_dir(path.lstrip("/")))
        self._removed.add(path)
        self._groups.discard(path)

    def update_item(
        self,
        item: pystac.Item,
        data: "xr.Dataset | Mapping[str, np.ndarray] | None" = None,
    ) -> str:
        """Replace an existing item; returns its node path.

        Without `data`, the item's arrays are kept (its ``assets`` are taken from
        `item` as given). With `data`, the item group is rewritten with only the new
        arrays. If the new datetime moves the item to another partition and it has
        arrays, `data` must be given.
        """
        path = self._validate(item)
        assert item.collection_id is not None
        old = self._find(item.id, item.collection_id)
        if data is not None or old != path:
            if data is None:
                self._flush()
                old_group = zarr.open_group(self._store, path=old.lstrip("/"), mode="r")
                if any(True for _ in old_group.array_keys()):
                    raise ValueError(
                        f"item {item.id!r} moves from {old} to {path} and has arrays: "
                        "pass data= to rewrite them"
                    )
            self._delete_group(old)
        self._write(item, path, data)
        return path

    def delete_item(self, item_id: str, collection: str) -> None:
        """Delete an item and its arrays."""
        path = self._find(item_id, collection)
        self._delete_group(path)
        self._written.pop((collection, item_id), None)
        self._added.discard((collection, item_id))

    # -- commit ---------------------------------------------------------------------

    def _check_new_ids(self) -> None:
        """Fail if an item added by `add_item` already exists in the base snapshot."""
        by_id: dict[str, set[str]] = {}
        for collection, item_id in self._added:
            by_id.setdefault(item_id, set()).add(collection)
        ids = sorted(by_id)
        for i in range(0, len(ids), 512):
            chunk = ids[i : i + 512]
            q: ic.Query = ic.Eq(ID_INDEX, chunk[0])
            for item_id in chunk[1:]:
                q = q | ic.Eq(ID_INDEX, item_id)
            for path in self.session.query(q):
                if path in self._removed:
                    continue
                collection, item_id = path.split("/")[1], path.rsplit("/", 1)[1]
                if collection in by_id.get(item_id, ()):
                    raise ValueError(
                        f"item {item_id!r} already exists in collection "
                        f"{collection!r} at {path}: use update_item"
                    )

    def commit(self) -> str | None:
        """Write what is buffered and commit; the snapshot id, ``None`` if nothing
        changed. The catalog moves to the new commit if it is on this branch."""
        if self._done:
            raise ValueError("the transaction is finished")
        self._flush()
        try:
            self._check_new_ids()
        except BaseException:
            self.session.discard_changes()
            self._done = True
            raise
        self._done = True
        if not self.session.has_uncommitted_changes:
            return None
        self.snapshot_id = self.session.commit(self.message)
        self.catalog._committed(self.branch)
        return self.snapshot_id
