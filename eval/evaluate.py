"""Offline evaluation: precision@K by articleType, plus embed and search latency.

python -m eval.evaluate <model.onnx> <collection-or-alias>
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
from qdrant_client import QdrantClient

from common.embed import Embedder

K = 5
WARMUP = 10  # queries excluded from latency


def evaluate(
    onnx_path: str,
    collection: str,
    qdrant_url: str = "http://localhost:6333",
    queries_csv: str = "data/queries.csv",
    k: int = K,
) -> dict:
    emb = Embedder.from_path(onnx_path)
    client = QdrantClient(url=qdrant_url)
    prec, lat = [], []
    for r in pd.read_csv(queries_csv).itertuples():
        img = Image.open(r.path.replace("\\", "/"))
        t0 = time.perf_counter()
        v = emb.embed([img])[0]
        t1 = time.perf_counter()
        hits = client.query_points(collection, query=v.tolist(), limit=k, with_payload=True).points
        t2 = time.perf_counter()
        prec.append(np.mean([h.payload["articleType"] == r.articleType for h in hits]))
        lat.append((t1 - t0, t2 - t1))

    lat = np.array(lat)[WARMUP:] * 1000
    e50, e99 = np.percentile(lat[:, 0], [50, 99])
    s50, s99 = np.percentile(lat[:, 1], [50, 99])
    return {
        f"precision_at_{k}": float(np.mean(prec)),
        "embed_p50_ms": float(e50),
        "embed_p99_ms": float(e99),
        "search_p50_ms": float(s50),
        "search_p99_ms": float(s99),
        "n_queries": len(prec),
    }


if __name__ == "__main__":
    m = evaluate(sys.argv[1], sys.argv[2], os.getenv("QDRANT_URL", "http://localhost:6333"))
    print(f"precision@{K}: {m[f'precision_at_{K}']:.3f}")
    print(f"embed  ms p50/p99: {m['embed_p50_ms']:.1f} / {m['embed_p99_ms']:.1f}")
    print(f"search ms p50/p99: {m['search_p50_ms']:.1f} / {m['search_p99_ms']:.1f}")

# v1 (ViT-B-32 / laion2b_s34b_b79k), local Qdrant:
# precision@5: 0.834
# embed  ms p50/p99: 29.3 / 59.9
# search ms p50/p99: 6.8 / 44.1
