# Design

How a STAC catalog is laid out in an Icechunk 3 repository and how searches run.
The package uses Icechunk's Python index API only. The spatial index itself (the
`xz2` transform and `Intersects` queries) is part of Icechunk and is described in
its own design documents.

## Layout

A STAC catalog is a repository. Node attributes hold the STAC JSON as it is,
so JSON Pointers into attributes are STAC field paths.

| STAC | Icechunk |
| --- | --- |
| Catalog | root group; attributes are the Catalog JSON |
| Collection | group `/{collection}`; attributes are the Collection JSON |
| Item | group `/{collection}/{partition}/{id}`; attributes are the Item JSON |
| Asset | array inside the item group; `href` is its relative path, type `application/vnd+zarr` |

`links` are not stored; they are rebuilt on read (`self`, `parent`, `collection`,
`root`) with hrefs `icechunk://repo/{node path}`, which a `pystac.StacIO` bound to the
catalog resolves by reading the repository, so `item.get_collection()` works. The
partition segment is the user's clustering control: a `strftime` format of the
item's `datetime` (or `start_datetime`), default `%Y/%m/%d`, or a function of the
item. It is a writer setting, not stored: reads go through the indexes and don't
depend on it. Collections are listed from the root group's children (no index).

## Indexes

All indexes are restricted to groups whose `/type` is `"Feature"`
(`{"and": [{"node_type": "group"}, {"attr": {"pointer": "/type", "eq": "Feature"}}]}`),
are created with the catalog, and are non-strict:

| index | type | selector |
| --- | --- | --- |
| `stac:id` | string | `/id` |
| `stac:collection` | string | `/collection` |
| `stac:datetime` | timestamp | `/properties/datetime` |
| `stac:start_datetime` | timestamp | `/properties/start_datetime` |
| `stac:end_datetime` | timestamp | `/properties/end_datetime` |
| `stac:bbox` | int64 + `xz2` (defaults) | `/bbox` |
| `stac:prop:{name}` | per property | `/properties/{name}` (opt-in at creation) |

## Search

Search parameters map to queries, combined with `And`:

| parameter | query |
| --- | --- |
| (none) | `Range(stac:id)`, unbounded: every item |
| `ids` | `Or(Eq(stac:id, …))` |
| `collections` | `Or(Eq(stac:collection, …))` |
| `bbox` | `Intersects(stac:bbox, bbox)`: the item's bbox, not its geometry |
| `intersects` | `Intersects` on the geometry's bounds, then an exact shapely test of the item geometry in Python (shapely required) |
| `datetime` `[a, b]` | `Range(stac:datetime, a, b + 1 ns)` or (`Range(stac:start_datetime, …, b + 1 ns)` and `Range(stac:end_datetime, a, …)`); an open end drops that bound |
| `datetime`, no item with an interval | `Range(stac:datetime, a, b + 1 ns)` alone, when index statistics show `stac:start_datetime` or `stac:end_datetime` has never had an entry |
| `query` on an indexed property | `Eq` / `Range` / `Or` of them |
| `query` on any other property | filter in Python on the returned records |

STAC intervals are closed and `Range` is half-open, so every operator is mapped to
the index's own value domain: `lte v` is `hi = succ(v)` (`v + 1` for `int64`, the
next float for `float64`, `v + "\0"` for strings, `+1 ns` for timestamps, which
are compared as nanosecond strings); `neq v` is `Range(hi=v) | Range(lo=succ(v))`;
`in` is an `Or` of `Eq`. On an `int64` index a fractional operand is rounded the
right way (`lt 20.5` is `hi = 21`) and `eq 20.5` matches nothing. An operator the
index can't express (an operand of another type, ordering on a `bool` index) is
filtered in Python instead. Both paths give a missing property, or a value of
another type, no match for any operator, `neq` included. `query` on `datetime`,
`start_datetime` or `end_datetime` uses their indexes.

`matched()` is a `count` query when no Python filter is left (`intersects` and
non-indexed `query` operators are the filters); otherwise it reads and filters
every candidate. Pages are read with `limit` + `after`, in batches of at least 2000
records that double up to 50,000 while the reader keeps going (see "Engine notes").
Results are in node-key order (by collection, partition, id), not by datetime.
`page(limit, after)` is the stateless form: it reads `limit + 1` matches after the
node path `after` (larger batches with Python filters), returns `limit`, and gives
the last one's path as the next token when the extra match exists.
`sortby`, `fields`, `filter` (CQL2) and the string form of `query` are not
supported.

## Writes

Writes go through `Catalog.transaction()`, a writable session committed on exit.
Item metadata is written as raw `zarr.json` documents in concurrent batches, not
through zarr's group API (about 45 µs an item, against about 400 µs for
`zarr.create_group`). `add_item` checks the id against the base snapshot in one
batched `Or(Eq(stac:id))` query at commit, since uncommitted writes are invisible
to queries; `update_item` and `delete_item` find the item through the index. An
update that moves an item with arrays to another partition needs its data again:
`Session.move` needs a rearrange session.

## Engine notes

A query costs about the same with a small `limit` as
for its whole candidate set (13 ms for an unbounded range over 50,000 entries,
whether 100 or 50,000 paths are returned), so short pages are read in larger
batches; `compact_indexes` only folds top-tier deltas, so after a few commits the
indexes live entirely in deltas, which queries read whole; the delta tier count is
not settable from Python.

## Interface

The Python interface follows `pystac-client`: `search(...)` returns an object
with `matched()`, `items()`, `pages()`, `item_collection()` and `items_as_dicts()`,
yielding `pystac.Item`. `open_dataset(item)` opens the item's group with xarray.
