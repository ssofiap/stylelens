# stylelens

Fashion visual search.

> Status: work in progress ⋆˚࿔

## what it does ⭑.ᐟ

Upload a clothing photo and get the most visually similar catalog items back.

## architecture ⭑.ᐟ

```
                 +-----------------+
 git push -----> | GitHub Actions  |--- lint, tests, build image ---> GHCR
                 +-----------------+

+-----------+    +------------------+     +--------------------+
|  Client   |--->|  FastAPI service |---->|  Qdrant            |
| (curl/UI) |    |  /search         |     |  catalog_v{N}      |
+-----------+    |  /healthz        |     |                    |
                 |  /metrics        |     +--------------------+
                 |  ONNX CLIP       |               ^
                 +--------+---------+               |
                          |                +--------+---------+
                          |                |  Indexer Job     |
              load        |                |  (K8s Job):      |
              model v{N}  v                |  embed catalog   |
                 +------------------+      |  with model v{N} |
                 |  MLflow registry |----->+------------------+
                 |  ONNX artifacts, |
                 |  eval metrics    |
                 +------------------+
```

API, Qdrant and the indexer run in kind. MLflow runs in Docker Compose.

## stack ⭑.ᐟ

| Layer | Choice |
|---|---|
| Embedding model | CLIP ViT-B/32 exported to ONNX (512-d), CPU |
| Vector DB | Qdrant, one collection per model version |
| Registry / tracking | MLflow |
| API | FastAPI, Uvicorn |
| Packaging | Multi-stage Docker, pinned dependencies |
| CI/CD | GitHub Actions, GHCR |
| Orchestration | Kubernetes (kind), Helm |
| Frontend | One static HTML page served by the API |
| Metrics | Prometheus client |

## repository layout ⭑.ᐟ

```
stylelens/
  app/                 FastAPI service and web UI
  common/              Shared code: preprocessing, embedding, registry, aliases, promotion
  data/                Catalog and query splits (images not included)
  indexer/             Catalog embedding + Qdrant upsert job
  eval/                Offline evaluation and promotion gate
  export/              PyTorch -> ONNX export and registration
  scripts/             promote / rollback
  tests/
  deploy/
    helm/              Charts: api, indexer; values for the Qdrant chart
    kind/              Local cluster config
  .github/workflows/   CI
```

## quickstart ⭑.ᐟ

Windows PowerShell, from the repo root. Needs Python 3.12+ and Docker Desktop.

```powershell
# 1. install
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
pip install torch open_clip_torch onnx pandas   # export and eval only

# 2. data: download fashion-product-images-small.zip (link below) into data/
Expand-Archive data\fashion-product-images-small.zip data\raw

# 3. MLflow + Qdrant
docker compose up -d

# 4. export and register v1 (metrics from an earlier local run)
python -m export.export_onnx
python -m export.register export/clip_vitb32_image.onnx --arch ViT-B-32 --pretrained laion2b_s34b_b79k --p5 0.834 --embed-p99-ms 59.9

# 5. index the catalog, make v1 champion
$env:MODEL_VERSION = "1"
python -m indexer.build_index
python -m common.promote move 1

# 6. run the API (same terminal)
uvicorn app.main:app --port 8000
```

Open `http://localhost:8000`, or:

```powershell
curl.exe -F "file=@data/raw/images/31914.jpg" "http://localhost:8000/search?k=5"
```

Docs at `/docs`, metrics at `/metrics`.

**checks**

```powershell
pytest -q
python -m eval.evaluate export/clip_vitb32_image.onnx catalog_v1
```

**upgrade the model**

```powershell
python -m export.export_onnx --pretrained openai --out export/v2/clip_vitb32_openai_image.onnx
python -m export.register export/v2/clip_vitb32_openai_image.onnx --arch ViT-B-32 --pretrained openai
$env:MODEL_VERSION = "<N>"; python -m indexer.build_index
.\scripts\promote.ps1 -Local     # gate, switch the API, move aliases
.\scripts\rollback.ps1 -Local    # back to previous, no reindex
python -m common.promote show
```

### run on Kubernetes

Needs `kind`, `kubectl`, `helm`, and steps 1-4 above. Copy `deploy/kind/cluster.example.yaml` to `deploy/kind/cluster.yaml` and set `hostPath` to your `data` folder.

```powershell
kind create cluster --name stylelens --config deploy/kind/cluster.yaml
helm repo add qdrant https://qdrant.github.io/qdrant-helm
helm install qdrant qdrant/qdrant --version 1.20.1 -f deploy/helm/qdrant-values.yaml --wait

$TAG = "sha-$(git rev-parse --short HEAD)"
docker build --provenance=false -t "ghcr.io/ssofiap/stylelens:$TAG" .
kind load docker-image "ghcr.io/ssofiap/stylelens:$TAG" --name stylelens

# index (~4 min), then the API (refuses to start without its collection)
helm install indexer deploy/helm/stylelens-indexer --set image.tag=$TAG --set-string model.version=1
kubectl wait --for=condition=complete job/indexer-v1 --timeout=30m
helm upgrade --install stylelens-api deploy/helm/stylelens-api --set image.tag=$TAG --set-string model.version=1 --wait --timeout 5m

# point the scripts at the cluster's Qdrant (6333 is the Compose one)
Start-Job { kubectl port-forward svc/qdrant 16333:6333 }
$env:QDRANT_URL = "http://localhost:16333"
python -m common.promote move 1   # later versions: .\scripts\promote.ps1
```

Open `http://localhost:8080`.

## model lifecycle ⭑.ᐟ

1. **register**: export to ONNX, log to MLflow, alias `candidate`
2. **index**: the indexer Job builds and verifies `catalog_vN`. It never moves aliases.
3. **gate**: `eval/gate.py` runs candidate and champion on the same holdout, each against its own collection. Blocks if precision@5 drops > 0.01 or embed p99 rises > 20%. Results go to MLflow; the version is tagged `gate=pass|fail`.
4. **promote**: `scripts/promote.ps1` gates, rolls out the API on vN with `helm upgrade --wait`, then moves `champion` and the Qdrant `catalog` alias. Old champion becomes `previous`.
5. **rollback**: same rollout for `previous`. Old collections are kept, so no reindex.

The API loads a model version and its own collection together, never through the alias: vectors from different models aren't comparable.

Promote and rollback are unit tested but not yet run end to end (the only candidate so far failed the gate).

## evaluation ⭑.ᐟ

- **Data:** [Fashion Product Images (small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), MIT. 5k catalog images, 500 held-out queries.
- **Metric:** precision@5, relevant = same article type. Coarse: ignores color, pattern, style. Random picks score ~0.057.

| Model | precision@5 | embed p50 / p99 (ms) | search p50 / p99 (ms) |
|---|---|---|---|
| v1 ViT-B/32 `laion2b_s34b_b79k` | 0.834 | 29.3 / 59.9 | 6.8 / 44.1 |

First gate run, v3 (`openai`) vs champion v1, same run:

| Model | precision@5 | embed p99 (ms) |
|---|---|---|
| v1 champion | 0.834 | 74.9 |
| v3 candidate | 0.792 | 55.3 |

Blocked: -0.042 precision@5. v1's p99 moved from 59.9 to 74.9 between runs on the same laptop, which is why the latency check compares against a champion measured in the same run.

Setup: Intel Core Ultra 7 258V, local (not in k8s), 500 queries one at a time, first 10 excluded, embed time includes preprocessing.

## monitoring ⭑.ᐟ

| Metric | Type |
|---|---|
| `stylelens_request_seconds` | histogram, end-to-end search latency |
| `stylelens_embed_seconds` | histogram, preprocessing + inference |
| `stylelens_search_seconds` | histogram, vector search |
| `stylelens_requests_total{status}` | counter |
| `stylelens_top1_similarity` | histogram, best-match cosine similarity |
| `stylelens_model_info` | serving model and collection |

Nothing scrapes them yet. Drift (planned): PSI on top-1 similarity and input image stats against a reference window. No labels in production, so these are proxies.

## license and data ⭑.ᐟ

Code: MIT. Images are not redistributed.
