# icechunk-stac

A STAC catalog stored in an Icechunk 3 repository and searched with the repository's
own secondary indexes. The Python API follows `pystac-client` and returns `pystac`
objects.

**Status: pre-alpha.** The API and the storage layout can change without notice.

## Requirements

`icechunk-stac` needs an `icechunk` build with spec version 3 repositories, secondary
indexes, and spatial indexes (the `xz2` transform and `Intersects` queries). No
released version of `icechunk` has these yet, so installing from PyPI alone does not
give a working setup: `import icechunk_stac` raises an `ImportError` that says so.

The build this package is developed and tested against is a commit on branch
`ic3-range-count` of [earth-mover/icechunk](https://github.com/earth-mover/icechunk),
pinned under `[tool.uv.sources]` in `pyproject.toml`. To install that build yourself
(it compiles from source, so it needs a Rust toolchain):

```sh
pip install "icechunk @ git+https://github.com/earth-mover/icechunk@43c321e8fe9a6f02ddfe088e04a56a396796908a#subdirectory=icechunk-python"
```

## Install

```sh
pip install icechunk-stac                    # core
pip install 'icechunk-stac[xarray,shapely]'  # open item data, search by geometry
pip install 'icechunk-stac[api]'             # serve a STAC API (FastAPI)
```

## Mapping

| STAC | Icechunk |
| --- | --- |
| Catalog | root group; attributes are the Catalog JSON |
| Collection | group `/{collection}`; attributes are the Collection JSON |
| Item | group `/{collection}/{partition}/{id}`; attributes are the Item JSON (no `links`) |
| Asset with data | Zarr array in the item group; `href` is its name, type `application/vnd+zarr` |

The partition defaults to `YYYY/MM/DD` of the item's datetime (or start_datetime).
Links are rebuilt on read. The catalog creates these indexes over item groups:
`stac:id`, `stac:collection`, `stac:datetime`, `stac:start_datetime`,
`stac:end_datetime` (timestamps), `stac:bbox` (an `xz2` spatial index), and
`stac:prop:{name}` for the properties you choose.

[docs/design.md](https://github.com/earth-mover/icechunk-stac/blob/main/docs/design.md) describes how each search parameter maps to an
index query.

## Usage

```python
import icechunk as ic
import icechunk_stac

repo = ic.Repository.create(ic.local_filesystem_storage("/tmp/cat"), spec_version=3)
cat = icechunk_stac.Catalog.create(
    repo,
    id="my-catalog",
    description="Scenes",
    property_indexes={"eo:cloud_cover": "float64", "platform": "string"},
)
with cat.transaction(message="ingest") as tx:   # commits on exit
    tx.add_collection(collection)                # a pystac.Collection
    tx.add_item(item)                            # metadata only
    tx.add_item(other, data=dataset)             # an xarray.Dataset or {name: ndarray}

cat = icechunk_stac.Catalog.open(repo, branch="main")   # or tag= / snapshot_id=
cat = icechunk_stac.Catalog.from_session(session)       # a session you hold; read-only
s = cat.search(
    bbox=[2.2, 48.8, 2.5, 48.9],
    datetime="2024-06-01/2024-06-30",
    query={"eo:cloud_cover": {"lt": 20}},
    limit=100,
)
s.matched()                 # a count query when the indexes answer everything
for item in s.items(): ...  # pystac.Item; also pages(), item_collection(), items_as_dicts()
page = s.page(limit=50)     # one page: page.items, page.next (a token, or None)
page = s.page(limit=50, after=page.next)   # stateless: works from another process
cat.get_item("S2B_...", collection="sentinel-2-l2a")
cat.open_dataset(item)      # the item's arrays as an xarray Dataset
```

### Asset hrefs

An asset written with `data=` is a Zarr array in the item group, stored with an href
relative to the item (`"B04"`), which a STAC client can't follow. The dict-producing
methods (`get_item_dict`, `page_as_dicts`, `items_as_dicts`, `pages_as_dicts`,
`item_collection_as_dict`) and the STAC API take an `asset_href` hook to publish
them:

```python
def asset_href(item_path, key, asset):   # item_path: the item's node path
    if icechunk_stac.assets.is_relative_href(asset.get("href")):
        return f"https://tiles.example.com{item_path}/{asset['href']}"  # new href
    return None                                                         # keep it

cat.get_item_dict("S2B_...", asset_href=asset_href)
s.page_as_dicts(asset_href=icechunk_stac.icechunk_alternate(repository="s3://bucket/cat"))
```

The hook returns a new href, a whole new asset dict, or `None` to keep the asset as
stored (the default without a hook). `icechunk_alternate(repository=..., href=...)`
keeps (or sets) the href and adds `alternate.icechunk` with the array's node path.

Search parameters:

| Parameter | Accepts | Notes |
| --- | --- | --- |
| `ids`, `collections` | strings | |
| `bbox` | 4 or 6 numbers | Matched against item bboxes. West > east crosses the antimeridian. |
| `intersects` | GeoJSON or `__geo_interface__` | Exact geometry test; needs shapely. |
| `datetime` | instants, `a/b`, `../b`, `a/..`, datetimes, 2-tuples, partial dates | Matches `datetime` in the closed interval, or an overlapping `start_datetime`/`end_datetime` (that part is left out of the query when no item has one). |
| `query` | `eq`, `neq`, `lt`, `lte`, `gt`, `gte`, `in` | Indexed properties use the index; others are filtered in Python. |
| `limit`, `max_items` | integers | Page size and total cap. |

`page()` / `page_as_dicts()` page without state: the token is the node path of the
page's last item, and items come in node-key order, so the next page is read after
it. Tokens are positions, valid in any snapshot; pin the snapshot (open the catalog
with `snapshot_id=`) for pages that neither miss nor repeat items as the catalog
changes.

To run searches with your own paging (in a server, say), compile them with
`icechunk_stac.compile_search(cat.property_indexes, bbox=..., ...)`: the `Plan` it
returns holds the index query (`plan.query`, `NOTHING` if nothing can match) and the
Python filters to apply to the records it returns (`plan.keep(attrs)`).

Not supported: `sortby` (results come in node-key order), `fields`, CQL2 `filter`,
and the string form of `query`.

## STAC API

`icechunk_stac.api` serves a catalog as a STAC API (Core, Collections, Features,
Item Search with GET and POST, and the Query extension):

```python
from icechunk_stac.api import create_app, create_router

session = repo.readonly_session(snapshot_id=snapshot)      # pin one snapshot
cat = icechunk_stac.Catalog.from_session(session)
app = create_app(cat, prefix="/stac", cors=True, asset_href=asset_href)
# or add the routes to your own app:
my_app.include_router(create_router(cat, prefix="/stac", max_limit=500))
```

Pages are linked by `next` links carrying a `token` (in the query string for GET,
in the body for POST) that is the node path of the page's last item; any server
process can resume from it. Responses have `numberMatched` when the indexes answer
the whole search. Links are absolute, from the request's base URL. `catalog` may be
a function returning the catalog to serve, to move to a new snapshot. Inside an
`asset_href` hook, `icechunk_stac.api.api_base_url()` is the API's URL for the
request, for hrefs that point back into your own routes.

## Development

With [uv](https://docs.astral.sh/uv/), `uv sync` builds the pinned `icechunk` (see
Requirements) from source, which takes a few minutes the first time:

```sh
uv sync --extra test
uv run pytest -q
uv run examples/demo.py                          # 50,000 items
uv run examples/demo.py --items 500000 --keep
```

With pip, install into an environment that already has a suitable `icechunk` build.
`--no-deps` keeps the installer from replacing that build with a release from PyPI.

```sh
pip install --no-deps -e .
pip install pystac pytest xarray shapely fastapi httpx
python -m pytest -q
```

The demo builds a synthetic Sentinel-2 / Landsat catalog on local storage (a temp
directory unless `--repo PATH`), runs a set of searches, and checks each against a
brute-force scan of the generated items, exiting non-zero on a mismatch. It also
reports timings and storage requests, opens one item's data, and prints index
statistics.

## License

Apache-2.0. See [LICENSE](https://github.com/earth-mover/icechunk-stac/blob/main/LICENSE).
