from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from common.aliases import alias_target, point_alias


@pytest.fixture
def client():
    c = QdrantClient(":memory:")
    for name in ("catalog_v1", "catalog_v2"):
        c.create_collection(name, vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    return c


def test_target_is_none_when_alias_is_absent(client):
    assert alias_target(client, "catalog") is None


def test_first_create(client):
    point_alias(client, "catalog", "catalog_v1", live=None)
    assert alias_target(client, "catalog") == "catalog_v1"


def test_swap_keeps_the_old_collection_and_can_roll_back(client):
    point_alias(client, "catalog", "catalog_v1", live=None)

    point_alias(client, "catalog", "catalog_v2", live="catalog_v1")
    assert alias_target(client, "catalog") == "catalog_v2"
    assert client.collection_exists("catalog_v1")

    point_alias(client, "catalog", "catalog_v1", live="catalog_v2")
    assert alias_target(client, "catalog") == "catalog_v1"


def test_swap_is_a_single_request():
    # Two requests would leave a moment where the alias does not exist.
    c = MagicMock()
    point_alias(c, "catalog", "catalog_v2", live="catalog_v1")
    c.update_collection_aliases.assert_called_once()
    ops = c.update_collection_aliases.call_args.kwargs["change_aliases_operations"]
    assert len(ops) == 2
