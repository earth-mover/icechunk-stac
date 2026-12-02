# Changelog

## Unreleased

- `compile_search`, `Plan`, `Nothing` and `NOTHING` are public, at the package's top
  level (and still in `icechunk_stac.search`), for servers that run searches with
  their own paging. `Plan` gained `matches_nothing`, `index_only` and `keep(attrs)`.
- `compile_search(..., has_intervals=False)` compiles `datetime` to a range on
  `stac:datetime` alone. `Catalog.has_intervals` (from index statistics, read once
  per snapshot) is `False` when no item has a `start_datetime`/`end_datetime`, and
  `Catalog.search` passes it on.
- `ItemSearch.page(limit, after)` and `page_as_dicts(...)`: stateless, resumable
  paging. They return an `ItemPage` (`items`, `paths`, `next`); `next` is the node
  path of the page's last item when more follow, and passing it back as `after`
  (from any process) gives the next page. Pages with Python filters are filled by
  as many index reads as it takes. `max_items` doesn't apply to `page`.
- `ItemSearch.plan` gives the compiled `Plan`.
- `Catalog.from_session(session, repo=None, branch=None)`: a catalog over a session
  you already hold (a server's read-only session pinned to a snapshot). Without
  `repo` it is read-only and `transaction` raises a `ValueError`; `Catalog.repo` is
  now optional.
- Asset hrefs on output: the dict-producing methods (`page_as_dicts`,
  `items_as_dicts`, `pages_as_dicts`, `item_collection_as_dict`, and the new
  `Catalog.get_item_dict`) take `asset_href(item_path, key, asset)`, returning a new
  href, a new asset, or `None` to keep it. `icechunk_alternate()` makes a hook that
  adds an `alternate` with the array's node path (alternate-assets extension). The
  stored hrefs (relative to the item group) are unchanged by default.
- `add_collection` / `update_collection` check collections before writing them: a
  `ValueError` for an `item_assets` entry with an `href` (the item-assets extension
  forbids it), a missing or malformed `extent` (spatial bbox, temporal interval), or
  a non-string `license`. Collections that were accepted before may now be
  rejected.
- `icechunk_stac.api` (extra `icechunk-stac[api]`, FastAPI): `create_router` /
  `create_app` serve a catalog as a STAC API: landing page, conformance,
  collections, items per collection, an item, and item search (GET and POST, with
  the query extension), with token paging, `numberMatched` when the indexes answer
  the search, absolute links, a configurable prefix, optional CORS and an
  `asset_href` hook (`api_base_url()` gives the request's API URL inside it).
  Importing `icechunk_stac` doesn't import FastAPI.
- `Catalog.get_collection_dict` and `Catalog.get_collection_dicts`: collections as
  STAC JSON, without pystac.

## 0.0.1 (unreleased)

First release with code. Version 0.0.0 was an empty placeholder.

- `Catalog`: create or open a STAC catalog in an Icechunk 3 repository; read
  collections and items; open an item's arrays with xarray.
- `Transaction`: add, update and delete collections and items, with optional array
  data, in one commit.
- `Catalog.search`: search by `ids`, `collections`, `bbox`, `intersects`, `datetime`
  and `query`, with paging, following the `pystac-client` interface.
