"""Move the `champion` model alias and the Qdrant `catalog` alias together.

python -m common.promote show          # print champion and previous versions
python -m common.promote get ALIAS     # print one alias's version (candidate, previous)
python -m common.promote move N        # champion -> N, previous -> old champion, catalog -> catalog_vN

Run this only after the API is serving version N: the API pins its own model and collection,
so these aliases record which version is live; they don't switch traffic by themselves.
"""

import os
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from qdrant_client import QdrantClient

from common.aliases import alias_target, point_alias
from common.registry import MODEL_NAME


def model_alias(ml: MlflowClient, alias: str) -> str | None:
    try:
        return str(ml.get_model_version_by_alias(MODEL_NAME, alias).version)
    except MlflowException:
        return None


def move(ml: MlflowClient, qd: QdrantClient, version: str, alias: str = "catalog") -> None:
    coll = f"catalog_v{version}"
    if not qd.collection_exists(coll):
        raise SystemExit(f"{coll} does not exist; run the indexer for v{version} first")
    old = model_alias(ml, "champion")
    if old == version:
        print(f"v{version} is already champion")
        return
    point_alias(qd, alias, coll, alias_target(qd, alias))
    ml.set_registered_model_alias(MODEL_NAME, "champion", version)
    if old:
        ml.set_registered_model_alias(MODEL_NAME, "previous", old)
    print(f"champion: v{old} -> v{version}; '{alias}' -> {coll}")


def main() -> None:
    import mlflow

    from common.registry import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    ml = MlflowClient()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "show":
        print(f"champion=v{model_alias(ml, 'champion')} previous=v{model_alias(ml, 'previous')}")
    elif cmd == "get" and len(sys.argv) == 3:
        v = model_alias(ml, sys.argv[2])
        if v is None:
            raise SystemExit(f"no '{sys.argv[2]}' alias in the registry")
        print(v)
    elif cmd == "move" and len(sys.argv) == 3:
        move(ml, QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333")), sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
