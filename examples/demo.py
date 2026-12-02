"""Build a synthetic STAC catalog in an Icechunk 3 repository and search it.

    python icechunk-stac/examples/demo.py [--items N] [--repo PATH] [--keep]

Two collections over about two years: a Sentinel-2-like one on a 1° tile grid over a
few land regions, and a Landsat-like one with ~1.7° tilted scenes, some of them
multi-day composites with start_datetime/end_datetime instead of a datetime. A few
items cross the antimeridian (Fiji), and a small fraction carry real arrays. Every
search is checked against a brute-force scan of the generated items; the script
exits non-zero if one disagrees.
"""

import argparse
import datetime as dt
import math
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

import icechunk as ic
import numpy as np
import pystac

import icechunk_stac as ist

try:
    import shapely
    import shapely.affinity
    import shapely.geometry

    HAVE_SHAPELY = True
except ImportError:
    HAVE_SHAPELY = False
try:
    import xarray as xr

    HAVE_XARRAY = True
except ImportError:
    HAVE_XARRAY = False

UTC = dt.UTC
START = dt.datetime(2023, 1, 1, tzinfo=UTC)
DAYS = 730
S2 = "sentinel-2-l2a"
LS = "landsat-c2-l2"
# (name, west, south, east, north) of the land regions with Sentinel tiles; Landsat
# covers them too, plus a wider band.
REGIONS = [
    ("western-europe", -2, 43, 8, 52),
    ("california", -124, 33, -117, 40),
    ("east-africa", 34, -6, 41, 1),
    ("india", 74, 17, 81, 24),
    ("se-australia", 144, -39, 151, -32),
    ("fiji", 177, -20, -178, -16),  # crosses the antimeridian
]
PROPERTY_INDEXES: dict[str, Any] = {"eo:cloud_cover": "float64", "platform": "string"}


# -- synthetic items ---------------------------------------------------------------


def wrap(lon: float) -> float:
    return (lon + 180.0) % 360.0 - 180.0


def footprint(corners: list[tuple[float, float]]) -> tuple[dict[str, Any], list[float]]:
    """A GeoJSON geometry and STAC bbox for a quadrilateral given in unwrapped
    longitudes (they may run past 180): split at the antimeridian if it crosses."""
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    ring = [[round(x, 5), round(y, 5)] for x, y in [*corners, corners[0]]]
    w, e = min(xs), max(xs)
    if e <= 180 or w >= 180:
        shift = -360.0 if w >= 180 else 0.0
        ring = [[x + shift, y] for x, y in ring]
        geom = {"type": "Polygon", "coordinates": [ring]}
        return geom, [round(w + shift, 5), min(ys), round(e + shift, 5), max(ys)]
    if not HAVE_SHAPELY:  # an axis-aligned approximation of both halves
        s, n = min(ys), max(ys)
        halves = [[[w, s], [180, s], [180, n], [w, n], [w, s]]]
        halves.append([[-180, s], [e - 360, s], [e - 360, n], [-180, n], [-180, s]])
        geom = {"type": "MultiPolygon", "coordinates": [[h] for h in halves]}
    else:
        poly = shapely.geometry.Polygon(ring)
        east = poly.intersection(shapely.geometry.box(w, -90, 180, 90))
        west = shapely.affinity.translate(
            poly.intersection(shapely.geometry.box(180, -90, e, 90)), xoff=-360
        )
        geom = shapely.geometry.mapping(shapely.geometry.MultiPolygon([east, west]))
        geom = {"type": "MultiPolygon", "coordinates": geom["coordinates"]}
    return geom, [round(w, 5), min(ys), round(e - 360, 5), max(ys)]


def iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def sentinel_tiles() -> list[tuple[float, float]]:
    tiles: list[tuple[float, float]] = []
    for _, w, s, e, n in REGIONS:
        e = e + 360 if e < w else e
        tiles += [(x, y) for x in range(w, e) for y in range(s, n)]
    return tiles


def sentinel_item(
    rng: np.random.Generator, tile: tuple[float, float], i: int
) -> dict[str, Any]:
    x, y = tile
    geom, bbox = footprint(
        [
            (x - 0.02, y - 0.02),
            (x + 1.02, y - 0.02),
            (x + 1.02, y + 1.02),
            (x - 0.02, y + 1.02),
        ]
    )
    t = START + dt.timedelta(seconds=int(rng.integers(0, DAYS * 86400)))
    platform = str(rng.choice(["sentinel-2a", "sentinel-2b", "sentinel-2c"]))
    tile_id = f"{int(wrap(x)) + 180:03d}{int(y) + 90:03d}"
    return {
        "type": "Feature",
        "stac_version": pystac.get_stac_version(),
        "stac_extensions": [],
        "id": f"S2{platform[-1].upper()}_T{tile_id}_{t:%Y%m%dT%H%M%S}_{i:07d}",
        "geometry": geom,
        "bbox": bbox,
        "properties": {
            "datetime": iso(t),
            "platform": platform,
            "constellation": "sentinel-2",
            "eo:cloud_cover": round(float(rng.beta(0.7, 1.4) * 100), 2),
            "view:sun_elevation": round(float(rng.uniform(15, 75)), 2),
            "s2:mgrs_tile": tile_id,
        },
        "collection": S2,
        "assets": {},
    }


def landsat_item(rng: np.random.Generator, i: int) -> dict[str, Any]:
    if rng.random() < 0.6:  # over a region, else anywhere in a broad land-ish band
        _, w, s, e, n = REGIONS[int(rng.integers(0, len(REGIONS)))]
        e = e + 360 if e < w else e
        cx, cy = rng.uniform(w, e), rng.uniform(s, n)
    else:
        cx, cy = rng.uniform(-180, 180), rng.uniform(-55, 70)
    half, tilt = 0.85, math.radians(12)
    corners = [
        (
            cx + dx * math.cos(tilt) - dy * math.sin(tilt),
            cy + dx * math.sin(tilt) + dy * math.cos(tilt),
        )
        for dx, dy in [(-half, -half), (half, -half), (half, half), (-half, half)]
    ]
    if min(c[0] for c in corners) >= 180:
        corners = [(x - 360, y) for x, y in corners]
    elif min(c[0] for c in corners) < -180:
        corners = [(x + 360, y) for x, y in corners]
    geom, bbox = footprint(corners)
    t = START + dt.timedelta(seconds=int(rng.integers(0, DAYS * 86400)))
    platform = str(rng.choice(["landsat-8", "landsat-9"]))
    props: dict[str, Any] = {
        "platform": platform,
        "eo:cloud_cover": round(float(rng.beta(0.7, 1.4) * 100), 2),
        "view:sun_elevation": round(float(rng.uniform(15, 75)), 2),
    }
    if rng.random() < 0.3:  # a composite over several days
        props["datetime"] = None
        props["start_datetime"] = iso(t)
        props["end_datetime"] = iso(t + dt.timedelta(days=int(rng.integers(1, 16))))
    else:
        props["datetime"] = iso(t)
    return {
        "type": "Feature",
        "stac_version": pystac.get_stac_version(),
        "stac_extensions": [],
        "id": f"L{platform[-1]}_{cx:+08.3f}_{cy:+07.3f}_{t:%Y%m%d}_{i:07d}",
        "geometry": geom,
        "bbox": bbox,
        "properties": props,
        "collection": LS,
        "assets": {},
    }


def generate(n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    tiles = sentinel_tiles()
    out = []
    for i in range(n):
        if i % 3 == 2:
            out.append(landsat_item(rng, i))
        else:
            out.append(sentinel_item(rng, tiles[int(rng.integers(0, len(tiles)))], i))
    return out


def collection(cid: str, title: str, gsd: float) -> pystac.Collection:
    extent = pystac.Extent(
        pystac.SpatialExtent([[-180.0, -90.0, 180.0, 90.0]]),
        pystac.TemporalExtent([[START, START + dt.timedelta(days=DAYS)]]),
    )
    c = pystac.Collection(
        cid, f"Synthetic {title} scenes", extent, title=title, license="CC-BY-4.0"
    )
    c.summaries.add("gsd", [gsd])
    return c


def sample_data(rng: np.random.Generator) -> Any:
    red = rng.uniform(0, 0.3, (32, 32)).astype("float32")
    nir = rng.uniform(0.1, 0.6, (32, 32)).astype("float32")
    if not HAVE_XARRAY:
        return {"red": red, "nir": nir}
    coords = {"y": np.arange(32) * 10.0, "x": np.arange(32) * 10.0}
    return xr.Dataset({"red": (("y", "x"), red), "nir": (("y", "x"), nir)}, coords=coords)


# -- the oracle --------------------------------------------------------------------


def parse(s: str | None) -> dt.datetime | None:
    return None if s is None else dt.datetime.fromisoformat(s)


def item_path(d: dict[str, Any]) -> str:
    p = d["properties"]
    t = parse(p.get("datetime") or p["start_datetime"])
    assert t is not None
    return f"/{d['collection']}/{t:%Y/%m/%d}/{d['id']}"


def boxes_meet(a: list[float], b: list[float]) -> bool:
    def xs(box: list[float]) -> list[tuple[float, float]]:
        w, e = box[0], box[2]
        return [(w, math.inf), (-math.inf, e)] if w > e else [(w, e)]

    return (
        a[1] <= b[3]
        and b[1] <= a[3]
        and any(a0 <= b1 and b0 <= a1 for a0, a1 in xs(a) for b0, b1 in xs(b))
    )


def in_interval(
    d: dict[str, Any], lo: dt.datetime | None, hi: dt.datetime | None
) -> bool:
    p = d["properties"]
    t = parse(p.get("datetime"))
    if t is not None and (lo is None or lo <= t) and (hi is None or t <= hi):
        return True
    s, e = parse(p.get("start_datetime")), parse(p.get("end_datetime"))
    return (
        s is not None
        and e is not None
        and (hi is None or s <= hi)
        and (lo is None or e >= lo)
    )


def oracle(
    items: list[dict[str, Any]], pred: Callable[[dict[str, Any]], bool]
) -> list[str]:
    return sorted((item_path(d) for d in items if pred(d)), key=lambda p: p.split("/"))


# -- the demo ----------------------------------------------------------------------


class Meter:
    """Storage requests made between two points, from a MeteredStorage."""

    def __init__(self, storage: Any) -> None:
        self.storage = storage
        self.last = self.counters()

    def counters(self) -> dict[tuple[str, str], tuple[int, int]]:
        return dict(self.storage.counters()) if self.storage is not None else {}

    def delta(self) -> str:
        now = self.counters()
        reqs, nbytes = 0, 0
        kinds: dict[str, int] = {}
        for key, (n, b) in now.items():
            dn = n - self.last.get(key, (0, 0))[0]
            db = b - self.last.get(key, (0, 0))[1]
            if dn:
                reqs += dn
                nbytes += db
                kinds[key[0]] = kinds.get(key[0], 0) + dn
        self.last = now
        if self.storage is None:
            return ""
        if not reqs:
            return "storage: 0 requests (cached)"
        parts = ", ".join(f"{k} {n}" for k, n in sorted(kinds.items()))
        return f"storage: {reqs} requests, {nbytes / 1024:.1f} KiB ({parts})"


def fmt_item(d: dict[str, Any]) -> str:
    p = d["properties"]
    when = p.get("datetime") or f"{p['start_datetime'][:10]}..{p['end_datetime'][5:10]}"
    b = ", ".join(f"{v:.2f}" for v in d["bbox"])
    return f"{d['id'][:44]:<44} {when[:19]:<20} cc={p['eo:cloud_cover']:5.1f}  [{b}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", type=int, default=50_000, help="number of items")
    ap.add_argument("--repo", help="repository directory (default: a new temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep the temp repository")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--commits", type=int, default=4, help="ingest commits")
    ap.add_argument(
        "--data-fraction", type=float, default=0.002, help="fraction of items with arrays"
    )
    args = ap.parse_args()
    ic.set_logs_filter("error")

    path = args.repo or tempfile.mkdtemp(prefix="icechunk-stac-demo-")
    keep = args.keep or args.repo is not None
    print(f"repository: {path}{'' if keep else ' (deleted at exit; --keep to keep it)'}")
    try:
        return run(args, path)
    finally:
        if not keep:
            shutil.rmtree(path, ignore_errors=True)


def run(args: argparse.Namespace, path: str) -> int:
    t0 = time.perf_counter()
    items = generate(args.items, args.seed)
    rng = np.random.default_rng(args.seed + 1)
    with_data = {i for i in range(len(items)) if rng.random() < args.data_fraction}
    gen_s = time.perf_counter() - t0
    n_ranges = sum(1 for d in items if d["properties"].get("start_datetime"))
    n_wrap = sum(1 for d in items if d["bbox"][0] > d["bbox"][2])
    print(
        f"generated {len(items):,} items in {gen_s:.1f}s: {n_ranges:,} with start/end, "
        f"{n_wrap} across the antimeridian, {len(with_data)} with arrays"
    )

    # -- ingest -------------------------------------------------------------------
    t0 = time.perf_counter()
    repo = ic.Repository.create(ic.local_filesystem_storage(path), spec_version=3)
    cat = ist.Catalog.create(
        repo,
        id="icechunk-stac-demo",
        description="A synthetic Sentinel-2 / Landsat catalog",
        property_indexes=PROPERTY_INDEXES,
    )
    per_commit = math.ceil(len(items) / args.commits)
    for c in range(args.commits):
        t1 = time.perf_counter()
        chunk = range(c * per_commit, min((c + 1) * per_commit, len(items)))
        with cat.transaction(message=f"ingest batch {c}") as tx:
            if c == 0:
                tx.add_collection(collection(S2, "Sentinel-2 L2A", 10.0))
                tx.add_collection(collection(LS, "Landsat C2 L2", 30.0))
            for i in chunk:
                item = pystac.Item.from_dict(items[i])
                tx.add_item(item, data=sample_data(rng) if i in with_data else None)
            t2 = time.perf_counter()
        print(
            f"  commit {c}: {len(chunk):,} items, writes {t2 - t1:.2f}s, "
            f"commit {time.perf_counter() - t2:.2f}s"
        )
    for i in with_data:  # the stored items have their data assets
        items[i]["assets"] = {
            name: {"href": name, "type": ist.ZARR_MEDIA_TYPE, "roles": ["data"]}
            for name in ("red", "nir")
        }
    ingest_s = time.perf_counter() - t0
    print(f"ingested in {ingest_s:.1f}s ({ingest_s / len(items) * 1e6:.0f} µs/item)")
    print()

    # -- searches, on a fresh repository handle with metered storage -----------------
    metered = ic.MeteredStorage(ic.local_filesystem_storage(path))
    repo = ic.Repository.open(metered)
    meter = Meter(metered)
    cat = ist.Catalog.open(repo, branch="main")
    print(f"opened {cat!r}: {meter.delta()}\n")

    def month(y: int, m: int) -> tuple[dt.datetime, dt.datetime]:
        nxt = dt.datetime(y + m // 12, m % 12 + 1, 1, tzinfo=UTC)
        return dt.datetime(y, m, 1, tzinfo=UTC), nxt - dt.timedelta(microseconds=1)

    paris = [2.22, 48.81, 2.47, 48.91]
    bay = [-122.6, 37.2, -121.7, 38.0]
    fiji = [179.6, -17.6, -179.7, -16.4]
    spring = (
        dt.datetime(2024, 3, 1, tzinfo=UTC),
        dt.datetime(2024, 5, 31, 23, 59, 59, tzinfo=UTC),
    )
    an_id = items[len(items) // 2]["id"]
    rhine = {  # a GeoJSON polygon along the upper Rhine
        "type": "Polygon",
        "coordinates": [
            [[7.4, 47.5], [8.3, 47.6], [8.6, 49.0], [7.9, 49.1], [7.4, 47.5]]
        ],
    }
    instant = dt.datetime(2024, 2, 15, 12, tzinfo=UTC)

    searches: list[tuple[str, dict[str, Any], Callable[[dict[str, Any]], bool]]] = [
        (
            "Paris, June 2024",
            {"bbox": paris, "datetime": "2024-06"},
            lambda d: boxes_meet(d["bbox"], paris) and in_interval(d, *month(2024, 6)),
        ),
        (
            "SF Bay, spring 2024, cloud cover < 10",
            {
                "bbox": bay,
                "datetime": "2024-03-01/2024-05-31T23:59:59Z",
                "query": {"eo:cloud_cover": {"lt": 10}},
            },
            lambda d: (
                boxes_meet(d["bbox"], bay)
                and in_interval(d, *spring)
                and d["properties"]["eo:cloud_cover"] < 10
            ),
        ),
        (
            "Landsat 9 scenes",
            {"collections": [LS], "query": {"platform": {"eq": "landsat-9"}}},
            lambda d: (
                d["collection"] == LS and d["properties"]["platform"] == "landsat-9"
            ),
        ),
        ("one item by id", {"ids": [an_id]}, lambda d: d["id"] == an_id),
        (
            "Fiji, across the antimeridian, 2024",
            {"bbox": fiji, "datetime": "2024"},
            lambda d: (
                boxes_meet(d["bbox"], fiji)
                and in_interval(
                    d,
                    dt.datetime(2024, 1, 1, tzinfo=UTC),
                    dt.datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC),
                )
            ),
        ),
        (
            "Landsat composites covering 2024-02-15T12:00Z",
            {"collections": LS, "datetime": instant},
            lambda d: d["collection"] == LS and in_interval(d, instant, instant),
        ),
        (
            "sun elevation > 70 (not indexed: filtered in Python)",
            {"collections": [S2], "query": {"view:sun_elevation": {"gt": 70}}},
            lambda d: (
                d["collection"] == S2 and d["properties"]["view:sun_elevation"] > 70
            ),
        ),
        ("everything", {}, lambda d: True),
    ]
    if HAVE_SHAPELY:
        rhine_shape = shapely.geometry.shape(rhine)
        searches.insert(
            5,
            (
                "upper Rhine polygon, 2023, cloud cover < 30",
                {
                    "intersects": rhine,
                    "datetime": "2023",
                    "query": {"eo:cloud_cover": {"lt": 30}},
                },
                lambda d: (
                    rhine_shape.intersects(shapely.geometry.shape(d["geometry"]))
                    and in_interval(
                        d,
                        dt.datetime(2023, 1, 1, tzinfo=UTC),
                        dt.datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC),
                    )
                    and d["properties"]["eo:cloud_cover"] < 30
                ),
            ),
        )
    else:
        print("(shapely is not installed: skipping the `intersects` search)\n")

    failures = 0
    for title, params, pred in searches:
        shown = ", ".join(f"{k}={v!r}" for k, v in params.items()) or "(no parameters)"
        if len(shown) > 150:
            shown = shown[:147] + "..."
        print(f"── {title}\n   search({shown})")
        t1 = time.perf_counter()
        s = cat.search(**params, limit=500)
        matched = s.matched()
        t_matched = time.perf_counter() - t1
        m_matched = meter.delta()
        t1 = time.perf_counter()
        first = list(cat.search(**params, max_items=3).items())
        t_first = time.perf_counter() - t1
        t1 = time.perf_counter()
        got = s.paths()
        t_all = time.perf_counter() - t1
        m_all = meter.delta()
        expected = oracle(items, pred)
        ok = got == expected and matched == len(expected)
        failures += not ok
        how = "count query" if s.index_only else "scan + Python filter"
        print(
            f"   matched {matched:,} ({how}, {t_matched * 1e3:.1f} ms)  "
            f"first 3 items {t_first * 1e3:.1f} ms  "
            f"all {len(got):,} paths {t_all * 1e3:.1f} ms"
        )
        if m_matched:
            print(f"   matched(): {m_matched}\n   all pages: {m_all}")
        for item in first:
            print("     " + fmt_item(item.to_dict(transform_hrefs=False)))
        print(
            "   oracle: "
            + ("OK" if ok else f"MISMATCH (expected {len(expected)}, got {len(got)})")
            + "\n"
        )

    # -- data ----------------------------------------------------------------------
    if with_data:
        i = min(with_data)
        data_item = cat.get_item(items[i]["id"], items[i]["collection"])
        assert data_item is not None
        print(f"── open_dataset({data_item.id!r}); assets {sorted(data_item.assets)}")
        if HAVE_XARRAY:
            print(cat.open_dataset(data_item))
        else:
            print("(xarray is not installed)")
        print()

    # -- index stats ----------------------------------------------------------------
    stats = cat.session.index_stats()
    n_deltas = max((len(i.get("deltas", [])) for i in stats["indexes"]), default=0)
    print(f"── index_stats(): index trees + up to {n_deltas} uncompacted deltas")
    print(f"   {'index':<26}{'entries':>9}{'delta puts':>12}{'objects':>9}{'stored':>12}")
    for idx in stats["indexes"]:
        parts = idx.get("deltas", [])
        puts = sum(p["puts"] for p in parts)
        objects = idx["objects"] + sum(p["objects"] for p in parts)
        stored = idx["stored_bytes"] + sum(p["stored_bytes"] for p in parts)
        print(
            f"   {idx['name']:<26}{idx['entries']:>9,}{puts:>12,}{objects:>9,}"
            f"{stored / 1024:>8.0f} KiB"
        )

    print(
        f"\n{'all searches match the oracle' if not failures else f'{failures} searches disagree with the oracle'}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
