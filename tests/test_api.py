"""The STAC API (`icechunk_stac.api`) against the same oracle as the catalog tests."""

import datetime as dt
import json
import subprocess
import sys
from typing import Any

import icechunk as ic
import numpy as np
import pystac
import pytest

import icechunk_stac as ist

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from test_catalog import (
    LO,
    POLYGON,
    Oracle,
    collection,
    edge_items,
    make_item,
    random_item,
)

from icechunk_stac.api import CONFORMS_TO, api_base_url, create_app

N_ITEMS = 120
BASE = "http://testserver/stac"


@pytest.fixture(scope="module")
def served() -> tuple[ist.Catalog, Oracle, str]:
    repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
    cat = ist.Catalog.create(
        repo,
        id="api-test",
        description="served",
        title="A served catalog",
        property_indexes={"eo:cloud_cover": "float64"},
    )
    oracle = Oracle()
    rng = np.random.default_rng(7)
    with cat.transaction(message="items") as tx:
        tx.add_collection(collection("sentinel"))
        tx.add_collection(collection("landsat"))
        for item in [*edge_items(), *(random_item(rng, i) for i in range(N_ITEMS))]:
            tx.add_item(item)
            oracle.put(item)
        data = make_item("with-data", "sentinel", [1.0, 1.0, 2.0, 2.0], datetime=LO)
        path = tx.add_item(data, data={"red": np.zeros((2, 2))})
    data.add_asset("red", pystac.Asset("red", media_type=ist.ZARR_MEDIA_TYPE))
    oracle.put(data)
    pinned = ist.Catalog.from_session(
        repo.readonly_session(snapshot_id=cat.session.snapshot_id)
    )
    return pinned, oracle, path


def asset_href(item_path: str, key: str, asset: dict[str, Any]) -> str:
    return f"{api_base_url()}/assets{item_path}/{asset['href']}"


@pytest.fixture(scope="module")
def client(served: tuple[ist.Catalog, Oracle, str]) -> TestClient:
    app = create_app(
        served[0], prefix="/stac", cors=True, asset_href=asset_href, max_limit=40
    )
    return TestClient(app)


def ok(r: Any, media: str = "application/json") -> Any:
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith(media)
    return r.json()


def ids_of(paths: list[str]) -> list[str]:
    return [p.rsplit("/", 1)[1] for p in paths]


def follow_get(client: TestClient, url: str) -> tuple[list[dict[str, Any]], list[Any]]:
    """Every feature of a paged GET search, following its next links; and the pages."""
    features: list[dict[str, Any]] = []
    pages = []
    while url:
        fc = ok(client.get(url), "application/geo+json")
        pages.append(fc)
        assert fc["numberReturned"] == len(fc["features"])
        features += fc["features"]
        nxt = [link for link in fc["links"] if link["rel"] == "next"]
        url = nxt[0]["href"] if nxt else ""
        if nxt:
            assert nxt[0]["method"] == "GET" and url.startswith(BASE)
    return features, pages


def test_import_does_not_need_fastapi() -> None:
    code = "import sys, icechunk_stac; assert 'fastapi' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_landing_and_conformance(client: TestClient) -> None:
    for url in ("/stac", "/stac/"):
        body = ok(client.get(url))
        assert body["type"] == "Catalog" and body["id"] == "api-test"
        assert body["title"] == "A served catalog"
        assert set(CONFORMS_TO) <= set(body["conformsTo"])
        rels = {(link["rel"], link["href"]) for link in body["links"]}
        assert ("self", BASE) in rels and ("root", BASE) in rels
        assert ("conformance", f"{BASE}/conformance") in rels
        assert ("data", f"{BASE}/collections") in rels
        assert ("search", f"{BASE}/search") in rels
        assert ("service-desc", "http://testserver/stac/api") in rels
        assert ("child", f"{BASE}/collections/landsat") in rels
    assert ok(client.get("/stac/conformance"))["conformsTo"] == body["conformsTo"]
    assert ok(client.get("/stac/api"))["openapi"].startswith("3.")


def test_collections(client: TestClient) -> None:
    body = ok(client.get("/stac/collections"))
    assert [c["id"] for c in body["collections"]] == ["landsat", "sentinel"]
    c = ok(client.get("/stac/collections/sentinel"))
    assert c["type"] == "Collection" and c["license"] == "CC-BY-4.0"
    links = {link["rel"]: link["href"] for link in c["links"]}
    assert links["self"] == f"{BASE}/collections/sentinel"
    assert links["items"] == f"{BASE}/collections/sentinel/items"
    assert links["root"] == BASE
    for missing in ("/stac/collections/nope", "/stac/collections/nope/items"):
        r = client.get(missing)
        assert r.status_code == 404 and r.json()["code"] == "NotFound"


def test_items_and_item(
    client: TestClient, served: tuple[ist.Catalog, Oracle, str]
) -> None:
    _, oracle, path = served
    features, pages = follow_get(client, "/stac/collections/landsat/items?limit=7")
    assert [f["id"] for f in features] == ids_of(oracle.search(collections=["landsat"]))
    assert len(pages) > 2 and all(p["numberReturned"] == 7 for p in pages[:-1])
    assert pages[0]["numberMatched"] == len(features)
    dated, _ = follow_get(
        client, "/stac/collections/sentinel/items?bbox=0,0,20,20&datetime=2024-03"
    )
    march = (LO, dt.datetime(2024, 3, 31, 23, 59, 59, 999999, tzinfo=dt.UTC))
    expected = oracle.search(
        collections=["sentinel"], bbox=[0, 0, 20, 20], interval=march
    )
    assert [f["id"] for f in dated] == ids_of(expected)
    assert "edge-lo" in ids_of(expected)
    item = ok(
        client.get("/stac/collections/sentinel/items/with-data"), "application/geo+json"
    )
    links = {link["rel"]: link["href"] for link in item["links"]}
    assert links["self"] == f"{BASE}/collections/sentinel/items/with-data"
    assert links["collection"] == f"{BASE}/collections/sentinel"
    # the asset_href hook publishes the array, with the request's base URL
    assert item["assets"]["red"]["href"] == f"{BASE}/assets{path}/red"
    r = client.get("/stac/collections/landsat/items/with-data")
    assert r.status_code == 404


@pytest.mark.parametrize(
    ("query", "expect"),
    [
        ("", {}),
        (
            "collections=landsat,sentinel&limit=9",
            {"collections": ["landsat", "sentinel"]},
        ),
        ("bbox=-30,-20,60,40&limit=5", {"bbox": [-30, -20, 60, 40]}),
        (
            "query=" + json.dumps({"eo:cloud_cover": {"lt": 30}}),
            {"query": {"eo:cloud_cover": {"lt": 30}}},
        ),
        # a Python filter: pages are filled by several reads, no numberMatched
        (
            "limit=6&query=" + json.dumps({"view:off_nadir": {"lt": 4}}),
            {"query": {"view:off_nadir": {"lt": 4}}},
        ),
        ("intersects=" + json.dumps(POLYGON), {"intersects": POLYGON}),
        ("ids=item-0001,edge-lo,nope", {"ids": ["item-0001", "edge-lo", "nope"]}),
    ],
)
def test_search_get_pages_every_item_once(
    client: TestClient,
    served: tuple[ist.Catalog, Oracle, str],
    query: str,
    expect: dict[str, Any],
) -> None:
    expected = ids_of(served[1].search(**expect))
    features, pages = follow_get(client, f"/stac/search?{query}")
    got = [f["id"] for f in features]
    assert got == expected
    assert len(set(got)) == len(got)
    indexed = "view:off_nadir" not in query and "intersects" not in query
    for p in pages:
        assert p.get("numberMatched") == (len(expected) if indexed else None)
        assert p["links"][0]["rel"] == "self"
    assert all(f["links"][0]["href"].startswith(BASE) for f in features)


def test_search_post_pages_every_item_once(
    client: TestClient, served: tuple[ist.Catalog, Oracle, str]
) -> None:
    body: dict[str, Any] | None = {
        "collections": ["sentinel"],
        "datetime": "2024-01-01T00:00:00Z/2024-12-31T23:59:59Z",
        "query": {"view:off_nadir": {"gte": 2}},
        "limit": 8,
    }
    expected = ids_of(
        served[1].search(collections=["sentinel"], query={"view:off_nadir": {"gte": 2}})
    )
    got: list[str] = []
    n_pages = 0
    while body is not None:
        fc = ok(client.post("/stac/search", json=body), "application/geo+json")
        n_pages += 1
        got += [f["id"] for f in fc["features"]]
        nxt = [link for link in fc["links"] if link["rel"] == "next"]
        if nxt:
            assert nxt[0]["method"] == "POST" and nxt[0]["href"] == f"{BASE}/search"
            assert nxt[0]["body"]["limit"] == 8 and nxt[0]["body"]["token"]
        body = nxt[0]["body"] if nxt else None
    assert got == expected and n_pages == -(-len(expected) // 8)


def test_limits_and_errors(client: TestClient) -> None:
    # limit is lowered to max_limit
    geojson = "application/geo+json"
    assert ok(client.get("/stac/search?limit=1000"), geojson)["numberReturned"] == 40
    r = client.post("/stac/search", json={"limit": 3})
    assert ok(r, geojson)["numberReturned"] == 3
    for bad in (
        "/stac/search?limit=0",
        "/stac/search?limit=ten",
        "/stac/search?bbox=1,2,3",
        "/stac/search?datetime=yesterday",
        "/stac/search?query=notjson",
        "/stac/search?sortby=datetime",
        "/stac/search?token=nope",
        "/stac/collections/sentinel/items?token=nope",
    ):
        r = client.get(bad)
        assert r.status_code == 400, bad
        assert r.json()["code"] == "BadRequest" and r.json()["description"]
    for body in (
        {"bbox": [0, 0, 1, 1], "intersects": POLYGON},
        {"collections": "sentinel"},
        {"sortby": [{"field": "datetime", "direction": "asc"}]},
        {"limit": -1},
        {"query": {"eo:cloud_cover": {"like": 1}}},
    ):
        r = client.post("/stac/search", json=body)
        assert r.status_code == 400, body


def test_cors(client: TestClient) -> None:
    r = client.options(
        "/stac/search",
        headers={
            "Origin": "https://radiantearth.github.io",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "*"
    r = client.get("/stac/collections", headers={"Origin": "https://example.com"})
    assert r.headers["access-control-allow-origin"] == "*"


def test_catalog_function_and_root_prefix(
    served: tuple[ist.Catalog, Oracle, str],
) -> None:
    calls = []

    def current() -> ist.Catalog:
        calls.append(1)
        return served[0]

    client = TestClient(create_app(current))
    body = ok(client.get("/"))
    assert body["links"][0]["href"] == "http://testserver"
    assert calls
    fc = ok(client.get("/search?limit=2"), "application/geo+json")
    assert fc["features"][0]["links"][0]["href"].startswith(
        "http://testserver/collections/"
    )
    # no hook: assets keep their stored hrefs; no CORS headers
    item = ok(client.get("/collections/sentinel/items/with-data"), "application/geo+json")
    assert item["assets"]["red"]["href"] == "red"
    r = client.get("/collections", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in r.headers
