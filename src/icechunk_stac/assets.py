"""Publishing asset hrefs: rewriting an item's assets when its JSON is produced.

Assets backed by data are Zarr arrays in the item group, and their stored ``href`` is
the array's name relative to the item (``"B04"``), which a STAC client can't follow.
The dict-producing methods (`ItemSearch.page_as_dicts`, `ItemSearch.items_as_dicts`,
`Catalog.get_item_dict`, ...) and the STAC API (`icechunk_stac.api`) take an
``asset_href`` hook that rewrites each asset on the way out::

    def asset_href(item_path, key, asset):
        if asset.get("type") == ZARR_MEDIA_TYPE:
            return f"https://data.example.com/repo{item_path}/{asset['href']}"
        return None  # keep the asset as stored

The default, no hook, keeps the stored hrefs. `icechunk_alternate` makes a hook that
keeps them too (or sets them with a function) and adds an ``alternate`` naming the
array's node path, from the alternate-assets extension.
"""

from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "ALTERNATE_ASSETS_EXTENSION",
    "AssetHref",
    "icechunk_alternate",
    "is_relative_href",
    "publish_assets",
]

type AssetHref = Callable[[str, str, dict[str, Any]], str | dict[str, Any] | None]
"""``asset_href(item_path, key, asset)``: called for each asset of an item as its JSON
is produced, with the item's node path, the asset's key and (a copy of) the asset as
stored. It returns the asset's new ``href`` (a string), the whole new asset (a dict),
or ``None`` to keep the asset as stored."""

ALTERNATE_ASSETS_EXTENSION = (
    "https://stac-extensions.github.io/alternate-assets/v1.2.0/schema.json"
)


def is_relative_href(href: Any) -> bool:
    """Whether `href` is relative to the item: not a URL and not an absolute path, as
    the hrefs of the arrays a transaction writes are."""
    return isinstance(href, str) and "://" not in href and not href.startswith("/")


def publish_assets(
    item_path: str, item: dict[str, Any], asset_href: AssetHref | None
) -> dict[str, Any]:
    """The item JSON `item` (stored at `item_path`) with its assets rewritten by
    `asset_href`; `item` itself if there is no hook or no asset.

    When a rewritten asset has an ``alternate``, the alternate-assets extension is
    added to ``stac_extensions``.
    """
    assets = item.get("assets")
    if asset_href is None or not isinstance(assets, Mapping) or not assets:
        return item
    out: dict[str, Any] = {}
    for key, asset in assets.items():
        new = asset_href(item_path, key, dict(asset))
        if new is None:
            out[key] = asset
        elif isinstance(new, str):
            out[key] = {**asset, "href": new}
        elif isinstance(new, Mapping):
            out[key] = dict(new)
        else:
            raise TypeError(
                f"asset_href for asset {key!r} of {item_path}: expected a str, a dict "
                f"or None, got {type(new).__name__}"
            )
    item = {**item, "assets": out}
    if any("alternate" in a for a in out.values()):
        exts = list(item.get("stac_extensions") or [])
        if ALTERNATE_ASSETS_EXTENSION not in exts:
            item["stac_extensions"] = [*exts, ALTERNATE_ASSETS_EXTENSION]
    return item


def icechunk_alternate(
    *,
    repository: str | None = None,
    href: Callable[[str, str, dict[str, Any]], str] | None = None,
    name: str = "icechunk",
) -> AssetHref:
    """A hook that gives each asset with a relative href (an array in the item group)
    an ``alternate`` describing the array in the repository::

        "alternate": {"icechunk": {"href": "/coll/2024/06/01/item/B04",
                                   "type": "application/vnd+zarr",
                                   "icechunk:repository": "s3://bucket/repo"}}

    Parameters
    ----------
    repository
        Where the repository is (a URL, say), added as ``icechunk:repository``.
    href
        ``href(item_path, key, asset)`` gives the asset's main href (a URL a client
        can read, for example); the stored href is kept without it.
    name
        The key of the alternate.

    Assets with absolute hrefs are left as they are.
    """

    def hook(item_path: str, key: str, asset: dict[str, Any]) -> dict[str, Any] | None:
        stored = asset.get("href")
        if not is_relative_href(stored):
            return None
        alt: dict[str, Any] = {"href": f"{item_path.rstrip('/')}/{stored}"}
        if "type" in asset:
            alt["type"] = asset["type"]
        if repository is not None:
            alt["icechunk:repository"] = repository
        out = {**asset, "alternate": {**(asset.get("alternate") or {}), name: alt}}
        if href is not None:
            out["href"] = href(item_path, key, asset)
        return out

    return hook
