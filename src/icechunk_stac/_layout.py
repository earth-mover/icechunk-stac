"""How STAC objects sit in the repository: index names, node paths, rebuilt links, and
raw reads and writes of group metadata."""

import json
from typing import Any

import icechunk as ic
import pystac
from zarr.core.buffer import Buffer, default_buffer_prototype
from zarr.core.sync import sync

# indexes created with every catalog, restricted to groups whose /type is "Feature"
ID_INDEX = "stac:id"
COLLECTION_INDEX = "stac:collection"
DATETIME_INDEX = "stac:datetime"
START_INDEX = "stac:start_datetime"
END_INDEX = "stac:end_datetime"
BBOX_INDEX = "stac:bbox"
PROPERTY_INDEX_PREFIX = "stac:prop:"
FEATURE_WHERE: dict[str, Any] = {
    "and": [{"node_type": "group"}, {"attr": {"pointer": "/type", "eq": "Feature"}}]
}
# property name -> index name of the built-in timestamp indexes
BUILTIN_PROPERTY_INDEXES = {
    "datetime": DATETIME_INDEX,
    "start_datetime": START_INDEX,
    "end_datetime": END_INDEX,
}

ZARR_MEDIA_TYPE = "application/vnd+zarr"
# hrefs are "icechunk://repo/{path}": "repo" stands for the catalog's repository
# (pystac reads a URL without a host as a relative file path)
HREF_PREFIX = "icechunk://repo"


def json_pointer(*segments: str) -> str:
    """A JSON Pointer from unescaped segments."""
    return "".join("/" + s.replace("~", "~0").replace("/", "~1") for s in segments)


def check_name(name: str, what: str) -> None:
    """Raise unless `name` can be one Zarr node name."""
    if (
        not isinstance(name, str)
        or not name
        or "/" in name
        or name in (".", "..")
        or name.startswith("__")
    ):
        raise ValueError(f"{what} {name!r} is not a valid node name")


def href(path: str) -> str:
    """The href of the node at `path` (``"/"`` is the catalog root)."""
    return HREF_PREFIX + path


def path_of_href(h: str) -> str:
    """The node path of an href made by `href`."""
    if not h.startswith(HREF_PREFIX):
        raise ValueError(f"not an href of this catalog: {h!r}")
    return "/" + h.removeprefix(HREF_PREFIX).strip("/")


def links(path: str, attrs: dict[str, Any]) -> list[dict[str, Any]]:
    """The links of the STAC object stored at `path`, which aren't stored."""
    root = {"rel": "root", "href": href("/"), "type": "application/json"}
    kind = attrs.get("type")
    if kind == "Feature":
        coll = {"href": href("/" + attrs["collection"]), "type": "application/json"}
        return [
            {"rel": "self", "href": href(path), "type": "application/geo+json"},
            {"rel": "parent", **coll},
            {"rel": "collection", **coll},
            root,
        ]
    if kind == "Collection":
        return [
            {"rel": "self", "href": href(path), "type": "application/json"},
            {"rel": "parent", "href": href("/"), "type": "application/json"},
            root,
        ]
    return [{"rel": "self", "href": href("/"), "type": "application/json"}, root]


def stac_dict(path: str, attrs: dict[str, Any]) -> dict[str, Any]:
    """The STAC JSON of the object stored at `path` with attributes `attrs`."""
    return {**attrs, "links": links(path, attrs)}


def stored_dict(obj: pystac.STACObject) -> dict[str, Any]:
    """The JSON stored in a node's attributes: the object's own, without links."""
    d = obj.to_dict(include_self_link=False, transform_hrefs=False)
    d.pop("links", None)
    return d


def metadata_key(path: str) -> str:
    """The store key of the ``zarr.json`` of the node at `path`."""
    p = path.strip("/")
    return f"{p}/zarr.json" if p else "zarr.json"


def group_document(attrs: dict[str, Any]) -> bytes:
    """A Zarr v3 group ``zarr.json``. NaN and infinities are rejected: not JSON."""
    doc = {"zarr_format": 3, "node_type": "group", "attributes": attrs}
    return json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()


def as_buffer(data: bytes) -> Buffer:
    return default_buffer_prototype().buffer.from_bytes(data)


def read_attrs(store: ic.IcechunkStore, path: str) -> dict[str, Any] | None:
    """The attributes of the group at `path`, ``None`` if there is no node there."""
    buf = sync(store.get(metadata_key(path), default_buffer_prototype()))
    if buf is None:
        return None
    doc = json.loads(buf.to_bytes())
    if doc.get("node_type") != "group":
        return None
    attrs: dict[str, Any] = doc.get("attributes", {})
    return attrs


class IcechunkStacIO(pystac.StacIO):
    """Resolves the links of objects read from a catalog by reading its repository,
    so that ``item.get_collection()`` and ``item.get_root()`` work. Read-only."""

    def __init__(self, catalog: Any) -> None:
        super().__init__()
        self._catalog = catalog

    def read_text(self, source: Any, *args: Any, **kwargs: Any) -> str:
        path = path_of_href(str(source))
        attrs = read_attrs(self._catalog.session.store, path)
        if attrs is None:
            raise ValueError(f"no STAC object at {source!r}")
        return json.dumps(stac_dict(path, attrs))

    def write_text(self, dest: Any, txt: str, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "icechunk catalogs are written with Catalog.transaction(), not pystac"
        )
