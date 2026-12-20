from unittest.mock import MagicMock

import pytest
from mlflow.exceptions import MlflowException
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from common.aliases import alias_target, point_alias
from common.promote import move
from eval.gate import decide

CHAMP = {"precision_at_5": 0.834, "embed_p99_ms": 60.0}


def test_equal_models_pass():
    assert decide(CHAMP, CHAMP, p5_margin=0.01, p99_ratio=1.2) == []


def test_small_drop_within_margin_passes():
    cand = {**CHAMP, "precision_at_5": 0.826}
    assert decide(CHAMP, cand, 0.01, 1.2) == []


def test_precision_regression_blocks():
    cand = {**CHAMP, "precision_at_5": 0.80}
    (reason,) = decide(CHAMP, cand, 0.01, 1.2)
    assert "precision@5" in reason


def test_latency_regression_blocks():
    cand = {**CHAMP, "embed_p99_ms": 80.0}
    (reason,) = decide(CHAMP, cand, 0.01, 1.2)
    assert "p99" in reason


def test_better_model_passes():
    assert decide(CHAMP, {"precision_at_5": 0.9, "embed_p99_ms": 50.0}, 0.01, 1.2) == []


@pytest.fixture
def qd():
    c = QdrantClient(":memory:")
    for name in ("catalog_v1", "catalog_v2"):
        c.create_collection(name, vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    point_alias(c, "catalog", "catalog_v1", live=None)
    return c


def _mlflow(champion: str | None):
    ml = MagicMock()
    if champion is None:
        ml.get_model_version_by_alias.side_effect = MlflowException("no alias")
    else:
        ml.get_model_version_by_alias.return_value.version = champion
    return ml


def test_promote_moves_both_aliases_and_remembers_previous(qd):
    ml = _mlflow("1")
    move(ml, qd, "2")
    assert alias_target(qd, "catalog") == "catalog_v2"
    ml.set_registered_model_alias.assert_any_call("stylelens-clip", "champion", "2")
    ml.set_registered_model_alias.assert_any_call("stylelens-clip", "previous", "1")
    assert qd.collection_exists("catalog_v1")  # kept for rollback


def test_promote_refuses_a_version_without_an_index(qd):
    ml = _mlflow("1")
    with pytest.raises(SystemExit):
        move(ml, qd, "3")
    assert alias_target(qd, "catalog") == "catalog_v1"
    ml.set_registered_model_alias.assert_not_called()
