"""A STAC catalog stored in an Icechunk 3 repository and searched with its indexes.

```python
import icechunk as ic
import icechunk_stac

repo = ic.Repository.create(ic.in_memory_storage(), spec_version=3)
cat = icechunk_stac.Catalog.create(
    repo, id="demo", description="...", property_indexes={"eo:cloud_cover": "float64"}
)
with cat.transaction(message="ingest") as tx:
    tx.add_collection(collection)
    tx.add_item(item)
items = cat.search(bbox=[-10, 35, 5, 45], datetime="2024-06").item_collection()
```
"""

from importlib.metadata import PackageNotFoundError, version

import icechunk as _ic

if not hasattr(_ic, "Intersects"):
    raise ImportError(
        "icechunk-stac needs an icechunk build with Icechunk 3 secondary and spatial "
        f"indexes (icechunk.Intersects); the installed icechunk {_ic.__version__} "
        "does not have them. See 'Requirements' in the icechunk-stac README."
    )

try:
    __version__ = version("icechunk-stac")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

from icechunk_stac._layout import (
    BBOX_INDEX,
    COLLECTION_INDEX,
    DATETIME_INDEX,
    END_INDEX,
    ID_INDEX,
    PROPERTY_INDEX_PREFIX,
    START_INDEX,
    ZARR_MEDIA_TYPE,
)
from icechunk_stac.assets import AssetHref, icechunk_alternate
from icechunk_stac.catalog import DEFAULT_PARTITION, Catalog, Partition, Transaction
from icechunk_stac.search import (
    NOTHING,
    ItemPage,
    ItemSearch,
    Nothing,
    Plan,
    compile_search,
)

__all__ = [
    "BBOX_INDEX",
    "COLLECTION_INDEX",
    "DATETIME_INDEX",
    "DEFAULT_PARTITION",
    "END_INDEX",
    "ID_INDEX",
    "NOTHING",
    "PROPERTY_INDEX_PREFIX",
    "START_INDEX",
    "ZARR_MEDIA_TYPE",
    "AssetHref",
    "Catalog",
    "ItemPage",
    "ItemSearch",
    "Nothing",
    "Partition",
    "Plan",
    "Transaction",
    "__version__",
    "compile_search",
    "icechunk_alternate",
]
