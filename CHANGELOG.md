# Changelog

## Unreleased

- `compile_search`, `Plan`, `Nothing` and `NOTHING` are public, at the package's top
  level (and still in `icechunk_stac.search`), for servers that run searches with
  their own paging. `Plan` gained `matches_nothing`, `index_only` and `keep(attrs)`.
- `compile_search(..., has_intervals=False)` compiles `datetime` to a range on
  `stac:datetime` alone. `Catalog.has_intervals` (from index statistics, read once
  per snapshot) is `False` when no item has a `start_datetime`/`end_datetime`, and
  `Catalog.search` passes it on.

## 0.0.1 (unreleased)

First release with code. Version 0.0.0 was an empty placeholder.

- `Catalog`: create or open a STAC catalog in an Icechunk 3 repository; read
  collections and items; open an item's arrays with xarray.
- `Transaction`: add, update and delete collections and items, with optional array
  data, in one commit.
- `Catalog.search`: search by `ids`, `collections`, `bbox`, `intersects`, `datetime`
  and `query`, with paging, following the `pystac-client` interface.
