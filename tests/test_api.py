import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as m
from common.embed import Embedder


class FakeSession:
    def get_inputs(self):
        return [type("Input", (), {"name": "x"})()]

    def run(self, _outputs, feeds):
        (x,) = feeds.values()
        assert x.shape == (1, 3, 224, 224)
        return [np.full((1, 512), 2.0, np.float32)]  # deliberately NOT unit-norm


class Hit:
    def __init__(self, id_, score):
        self.id = id_
        self.score = score
        self.payload = {"articleType": "Tshirts"}


class FakeResult:
    def __init__(self, points):
        self.points = points


class FakeQdrant:
    def __init__(self):
        self.query = None
        self.collection = None

    def query_points(self, collection, query, limit):
        self.collection = collection
        self.query = np.asarray(query)
        return FakeResult([Hit(i, 0.9 - 0.01 * i) for i in range(limit)])


@pytest.fixture
def client(monkeypatch):
    q = FakeQdrant()
    monkeypatch.setitem(m.state, "embedder", Embedder(FakeSession()))
    monkeypatch.setitem(m.state, "qdrant", q)
    monkeypatch.setitem(m.state, "version", "3")
    monkeypatch.setitem(m.state, "collection", "catalog_v3")
    # No with: lifespan does not run, so no MLflow/Qdrant connection is attempted.
    return TestClient(m.app), q


def png_bytes(w=300, h=200):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 40, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_healthz_reports_version(client):
    c, _ = client
    assert c.get("/healthz").json() == {
        "status": "ok",
        "model_version": "3",
        "collection": "catalog_v3",
    }


@pytest.mark.parametrize(
    ("version", "override", "expected"),
    [("7", None, "catalog_v7"), ("local", None, "catalog"), ("7", "custom", "custom")],
)
def test_collection_follows_model_version(version, override, expected):
    assert m.collection_for(version, override) == expected


def test_search_queries_the_models_own_collection(client):
    # Never the moving `catalog` alias: that would mix vector spaces after a promotion.
    c, q = client
    c.post("/search", files={"file": ("a.png", png_bytes(), "image/png")})
    assert q.collection == "catalog_v3"


def test_search_returns_k_and_normalizes_query(client):
    c, q = client
    r = c.post("/search?k=3", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 3
    assert r.json()["model_version"] == "3"
    assert np.isclose(np.linalg.norm(q.query), 1.0, atol=1e-5)  # must match indexer


def test_invalid_image_is_400(client):
    c, _ = client
    r = c.post("/search", files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 400


@pytest.mark.parametrize("k", [0, 51])
def test_k_bounds(client, k):
    c, _ = client
    r = c.post(f"/search?k={k}", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 422


def test_index_page_is_served(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200
    assert "StyleLens" in r.text


def test_images(client, monkeypatch, tmp_path):
    c, _ = client
    monkeypatch.setattr(m, "IMAGE_DIR", tmp_path)
    (tmp_path / "7.jpg").write_bytes(b"jpg")
    assert c.get("/images/7").content == b"jpg"
    assert c.get("/images/8").status_code == 404
    assert c.get("/images/..%5Csecret").status_code in (404, 422)


def test_metrics_exposed(client):
    c, _ = client
    assert "stylelens_requests_total" in c.get("/metrics").text
