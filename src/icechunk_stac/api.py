"""A STAC API serving a `Catalog`, with FastAPI (``pip install 'icechunk-stac[api]'``).

```python
import icechunk_stac
from icechunk_stac.api import create_app

session = repo.readonly_session(snapshot_id=...)   # one pinned snapshot
app = create_app(icechunk_stac.Catalog.from_session(session), prefix="/stac", cors=True)
# uvicorn module:app
```

It implements STAC API Core, Collections, Features (``/collections/{id}/items``) and
Item Search (GET and POST) with the Query extension. Searches are `Catalog.search`'s:
the index query, then its Python filters. Paging is by token: a page's ``next`` link
carries the node path of its last item, and the next page is read after it
(`ItemSearch.page`), so tokens work across processes and pages cost the same however
deep. ``numberMatched`` is given when the indexes answer the whole search (a count
query). Links are absolute, built from the request's base URL and the prefix.

`create_router` gives an ``APIRouter`` to include in your own app (include it without
an extra prefix: pass `prefix` here); `create_app` gives a FastAPI app with optional
CORS. Asset hrefs are published with an `asset_href` hook (see
`icechunk_stac.assets`); inside it, `api_base_url` gives the API's base URL for the
request being served.
"""

import contextvars
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any

try:
    from fastapi import APIRouter, Body, FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
except ImportError as e:  # pragma: no cover - exercised without fastapi
    raise ImportError(
        "icechunk_stac.api needs FastAPI: pip install 'icechunk-stac[api]'"
    ) from e

from icechunk_stac.assets import AssetHref
from icechunk_stac.catalog import Catalog

__all__ = [
    "CONFORMS_TO",
    "STAC_VERSION",
    "api_base_url",
    "create_app",
    "create_router",
]

STAC_VERSION = "1.1.0"
CONFORMS_TO = [
    "https://api.stacspec.org/v1.0.0/core",
    "https://api.stacspec.org/v1.0.0/collections",
    "https://api.stacspec.org/v1.0.0/ogcapi-features",
    "https://api.stacspec.org/v1.0.0/item-search",
    "https://api.stacspec.org/v1.0.0/item-search#query",
    "http://www.opengis.net/spec/ogcapi-features-1/1.0/conf/core",
    "http://www.opengis.net/spec/ogcapi-features-1/1.0/conf/geojson",
]
OAS30 = "http://www.opengis.net/spec/ogcapi-features-1/1.0/conf/oas30"
JSON = "application/json"
GEOJSON = "application/geo+json"
# search parameters, and the STAC API ones this API doesn't support
SEARCH_FIELDS = ("ids", "collections", "bbox", "intersects", "datetime", "query")
UNSUPPORTED = ("sortby", "fields", "filter", "filter-lang", "filter_lang", "filter-crs")

type _Handler = Callable[..., JSONResponse]

_base_url: contextvars.ContextVar[str] = contextvars.ContextVar("icechunk_stac_api_base")


def api_base_url() -> str:
    """The base URL of the STAC API (the landing page, without a trailing slash) for
    the request being served: for `asset_href` hooks that link back into the API.
    A `LookupError` outside a request."""
    return _base_url.get()


class _Error(Exception):
    def __init__(self, status: int, description: str) -> None:
        super().__init__(description)
        self.status = status
        self.description = description


def _bad(description: str) -> _Error:
    return _Error(400, description)


def _not_found(description: str) -> _Error:
    return _Error(404, description)


def _response(body: Any, media_type: str = JSON) -> JSONResponse:
    return JSONResponse(body, media_type=media_type)


def _error_response(e: _Error) -> JSONResponse:
    code = {400: "BadRequest", 404: "NotFound"}.get(e.status, "Error")
    return JSONResponse(
        {"code": code, "description": e.description}, status_code=e.status
    )


def _json_param(name: str, value: str | None) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise _bad(f"{name}: expected JSON") from e


def create_router(
    catalog: Catalog | Callable[[], Catalog],
    *,
    prefix: str = "",
    asset_href: AssetHref | None = None,
    default_limit: int = 10,
    max_limit: int = 1000,
    openapi_url: str | None = None,
) -> APIRouter:
    """A FastAPI router serving `catalog` as a STAC API under `prefix`.

    Parameters
    ----------
    catalog
        The catalog, or a function giving the catalog to serve each request with
        (to move to a new snapshot without rebuilding the router). Serve a catalog
        pinned to a snapshot (`Catalog.open` with ``snapshot_id=``, or
        `Catalog.from_session`) for consistent paging.
    prefix
        Where the API is, e.g. ``"/stac"`` (``""``: at the root). Include the router
        in your app without another prefix.
    asset_href
        Rewrites each asset of the items served (see `icechunk_stac.assets`);
        `api_base_url` gives the API's base URL inside it. Stored hrefs by default.
    default_limit, max_limit
        The page size without ``limit``, and the largest one: a larger ``limit`` is
        lowered to it, as the STAC API specifies.
    openapi_url
        The path of the app's OpenAPI document, linked as ``service-desc`` from the
        landing page.
    """
    if not 1 <= default_limit <= max_limit:
        raise ValueError("need 1 <= default_limit <= max_limit")
    prefix = prefix.rstrip("/")
    router = APIRouter(prefix=prefix)

    def get_catalog() -> Catalog:
        return catalog if isinstance(catalog, Catalog) else catalog()

    def base(request: Request) -> str:
        b = str(request.base_url).rstrip("/") + prefix
        _base_url.set(b)
        return b

    def limit_of(value: Any) -> int:
        if value is None:
            return default_limit
        try:
            n = int(value)
        except (TypeError, ValueError) as e:
            raise _bad(f"limit: expected an integer, got {value!r}") from e
        if isinstance(value, bool) or n < 1:
            raise _bad(f"limit must be at least 1, got {value!r}")
        return min(n, max_limit)

    def collection_json(b: str, d: dict[str, Any]) -> dict[str, Any]:
        cid = d["id"]
        out = {**d}
        if isinstance(d.get("item_assets"), Mapping):
            # written before collections were checked: the extension forbids hrefs
            out["item_assets"] = {
                k: {f: v for f, v in a.items() if f != "href"}
                for k, a in d["item_assets"].items()
            }
        out["links"] = [
            {"rel": "self", "href": f"{b}/collections/{cid}", "type": JSON},
            {"rel": "parent", "href": b, "type": JSON},
            {"rel": "root", "href": b, "type": JSON},
            {"rel": "items", "href": f"{b}/collections/{cid}/items", "type": GEOJSON},
        ]
        return out

    def item_json(b: str, d: dict[str, Any]) -> dict[str, Any]:
        coll = f"{b}/collections/{d['collection']}"
        return {
            **d,
            "links": [
                {"rel": "self", "href": f"{coll}/items/{d['id']}", "type": GEOJSON},
                {"rel": "parent", "href": coll, "type": JSON},
                {"rel": "collection", "href": coll, "type": JSON},
                {"rel": "root", "href": b, "type": JSON},
            ],
        }

    def get_collection(cat: Catalog, cid: str) -> dict[str, Any]:
        try:
            d = cat.get_collection_dict(cid)
        except ValueError:
            d = None
        if d is None:
            raise _not_found(f"no collection {cid!r}")
        return d

    def search_page(
        b: str,
        params: Mapping[str, Any],
        limit: int,
        token: str | None,
        self_href: str,
        next_link: Callable[[str], dict[str, Any]],
    ) -> JSONResponse:
        cat = get_catalog()
        try:
            s = cat.search(**{k: v for k, v in params.items() if v is not None})
            page = s.page_as_dicts(limit, after=token, asset_href=asset_href)
        except (ValueError, TypeError, ImportError) as e:
            raise _bad(str(e)) from e
        links = [
            {"rel": "self", "href": self_href, "type": GEOJSON},
            {"rel": "root", "href": b, "type": JSON},
        ]
        if page.next is not None:
            links.append(next_link(page.next))
        fc: dict[str, Any] = {
            "type": "FeatureCollection",
            "features": [item_json(b, d) for d in page.items],
            "links": links,
            "numberReturned": len(page.items),
        }
        if s.index_only:
            fc["numberMatched"] = s.matched()
        return _response(fc, GEOJSON)

    def get_next(request: Request) -> Callable[[str], dict[str, Any]]:
        def link(token: str) -> dict[str, Any]:
            href = str(request.url.include_query_params(token=token))
            return {"rel": "next", "href": href, "type": GEOJSON, "method": "GET"}

        return link

    def get(path: str, summary: str) -> Callable[[_Handler], _Handler]:
        """Route GET (documented) and HEAD (not) requests on `path` to a handler."""

        def register(fn: _Handler) -> _Handler:
            router.add_api_route(path, fn, methods=["GET"], summary=summary)
            router.add_api_route(path, fn, methods=["HEAD"], include_in_schema=False)
            return fn

        return register

    def handle(fn: Callable[[], JSONResponse]) -> JSONResponse:
        try:
            return fn()
        except _Error as e:
            return _error_response(e)

    # -- routes ------------------------------------------------------------------------

    def landing(request: Request) -> JSONResponse:
        b = base(request)
        cat = get_catalog()
        d = cat.to_dict()
        links = [
            {"rel": "self", "href": b, "type": JSON},
            {"rel": "root", "href": b, "type": JSON},
            {"rel": "conformance", "href": f"{b}/conformance", "type": JSON},
            {"rel": "data", "href": f"{b}/collections", "type": JSON},
            {"rel": "search", "href": f"{b}/search", "type": GEOJSON, "method": "GET"},
            {"rel": "search", "href": f"{b}/search", "type": GEOJSON, "method": "POST"},
        ]
        if openapi_url is not None:
            root = str(request.base_url).rstrip("/")
            links.append(
                {
                    "rel": "service-desc",
                    "href": root + openapi_url,
                    "type": "application/vnd.oai.openapi+json;version=3.0",
                }
            )
        links += [
            {"rel": "child", "href": f"{b}/collections/{c['id']}", "type": JSON}
            for c in cat.get_collection_dicts()
        ]
        body = {
            "type": "Catalog",
            "stac_version": d.get("stac_version", STAC_VERSION),
            "id": d["id"],
            **({"title": d["title"]} if d.get("title") else {}),
            "description": d.get("description", ""),
            "conformsTo": conforms_to,
            "links": links,
        }
        return _response(body)

    conforms_to = [*CONFORMS_TO, *([OAS30] if openapi_url is not None else [])]
    get("/", "Landing page")(landing)
    if prefix:  # the landing page at the prefix itself, too
        router.add_api_route(
            "", landing, methods=["GET", "HEAD"], include_in_schema=False
        )

    @get("/conformance", "Conformance")
    def conformance() -> JSONResponse:
        return _response({"conformsTo": conforms_to})

    @get("/collections", "Collections")
    def collections(request: Request) -> JSONResponse:
        b = base(request)
        cols = [collection_json(b, d) for d in get_catalog().get_collection_dicts()]
        return _response(
            {
                "collections": cols,
                "links": [
                    {"rel": "self", "href": f"{b}/collections", "type": JSON},
                    {"rel": "root", "href": b, "type": JSON},
                ],
            }
        )

    @get("/collections/{collection_id}", "A collection")
    def collection(collection_id: str, request: Request) -> JSONResponse:
        def run() -> JSONResponse:
            b = base(request)
            return _response(
                collection_json(b, get_collection(get_catalog(), collection_id))
            )

        return handle(run)

    @get("/collections/{collection_id}/items", "A collection's items")
    def items(
        collection_id: str,
        request: Request,
        bbox: str | None = None,
        datetime: str | None = None,
        limit: str | None = None,
        token: str | None = None,
    ) -> JSONResponse:
        def run() -> JSONResponse:
            b = base(request)
            get_collection(get_catalog(), collection_id)
            params = {"collections": [collection_id], "bbox": bbox, "datetime": datetime}
            return search_page(
                b, params, limit_of(limit), token, str(request.url), get_next(request)
            )

        return handle(run)

    @get("/collections/{collection_id}/items/{item_id}", "An item")
    def item(collection_id: str, item_id: str, request: Request) -> JSONResponse:
        def run() -> JSONResponse:
            b = base(request)
            d = get_catalog().get_item_dict(item_id, collection_id, asset_href=asset_href)
            if d is None:
                raise _not_found(f"no item {item_id!r} in collection {collection_id!r}")
            return _response(item_json(b, d), GEOJSON)

        return handle(run)

    @get("/search", "Search (GET)")
    def search_get(
        request: Request,
        ids: str | None = None,
        collections: str | None = None,
        bbox: str | None = None,
        intersects: str | None = None,
        datetime: str | None = None,
        query: str | None = None,
        limit: str | None = None,
        token: str | None = None,
    ) -> JSONResponse:
        def run() -> JSONResponse:
            b = base(request)
            unsupported = [p for p in UNSUPPORTED if p in request.query_params]
            if unsupported:
                raise _bad(f"not supported: {', '.join(unsupported)}")
            params = {
                "ids": ids,
                "collections": collections,
                "bbox": bbox,
                "intersects": _json_param("intersects", intersects),
                "datetime": datetime,
                "query": _json_param("query", query),
            }
            return search_page(
                b, params, limit_of(limit), token, str(request.url), get_next(request)
            )

        return handle(run)

    @router.post("/search", summary="Search (POST)")
    def search_post(
        request: Request, body: Annotated[dict[str, Any], Body()]
    ) -> JSONResponse:
        def run() -> JSONResponse:
            b = base(request)
            unsupported = [p for p in UNSUPPORTED if body.get(p) is not None]
            if unsupported:
                raise _bad(f"not supported: {', '.join(unsupported)}")
            for name in ("ids", "collections", "bbox"):
                if body.get(name) is not None and not isinstance(body[name], list):
                    raise _bad(f"{name}: expected a list")
            token = body.get("token")
            if token is not None and not isinstance(token, str):
                raise _bad("token: expected a string")
            params = {k: body.get(k) for k in SEARCH_FIELDS}
            rest = {k: v for k, v in body.items() if k != "token"}

            def next_link(nxt: str) -> dict[str, Any]:
                return {
                    "rel": "next",
                    "href": f"{b}/search",
                    "type": GEOJSON,
                    "method": "POST",
                    "body": {**rest, "token": nxt},
                    "merge": False,
                }

            return search_page(
                b, params, limit_of(body.get("limit")), token, f"{b}/search", next_link
            )

        return handle(run)

    return router


def create_app(
    catalog: Catalog | Callable[[], Catalog],
    *,
    prefix: str = "",
    cors: bool | Sequence[str] = False,
    asset_href: AssetHref | None = None,
    default_limit: int = 10,
    max_limit: int = 1000,
    **fastapi_kwargs: Any,
) -> FastAPI:
    """A FastAPI app serving `catalog` as a STAC API (see `create_router`).

    `cors` answers cross-origin requests (preflights included) from any origin with
    ``True``, or from the given origins, so that browser clients (STAC Browser) can
    read the API. The OpenAPI document is at ``{prefix}/api``, its HTML view at
    ``{prefix}/api.html``. `fastapi_kwargs` go to `FastAPI`.
    """
    prefix = prefix.rstrip("/")
    fastapi_kwargs.setdefault("title", "STAC API")
    fastapi_kwargs.setdefault("openapi_url", f"{prefix}/api")
    fastapi_kwargs.setdefault("docs_url", f"{prefix}/api.html")
    fastapi_kwargs.setdefault("redoc_url", None)
    app = FastAPI(**fastapi_kwargs)
    if cors:
        origins = ["*"] if cors is True else list(cors)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "HEAD", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    app.include_router(
        create_router(
            catalog,
            prefix=prefix,
            asset_href=asset_href,
            default_limit=default_limit,
            max_limit=max_limit,
            openapi_url=app.openapi_url,
        )
    )
    return app
