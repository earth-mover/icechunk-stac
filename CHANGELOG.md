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

## 0.0.1 (unreleased)

First release with code. Version 0.0.0 was an empty placeholder.

- `Catalog`: create or open a STAC catalog in an Icechunk 3 repository; read
  collections and items; open an item's arrays with xarray.
- `Transaction`: add, update and delete collections and items, with optional array
  data, in one commit.
- `Catalog.search`: search by `ids`, `collections`, `bbox`, `intersects`, `datetime`
  and `query`, with paging, following the `pystac-client` interface.
