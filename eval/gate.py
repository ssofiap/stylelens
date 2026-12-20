"""Promotion gate: measure `candidate` and `champion` on the same holdout, block regressions.

python -m eval.gate [--candidate N] [--p5-margin 0.01] [--p99-ratio 1.2]

Each model is evaluated against its own collection (catalog_vN): a model can only be measured
in its own vector space. Exit code 0 = candidate may be promoted, 1 = blocked.
"""

import argparse
import os
import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from common.registry import MLFLOW_URI, MODEL_NAME, resolve

P5 = "precision_at_5"
P99 = "embed_p99_ms"


def decide(champion: dict, candidate: dict, p5_margin: float, p99_ratio: float) -> list[str]:
    """Return the reasons to block the candidate; empty means it passes."""
    reasons = []
    if candidate[P5] < champion[P5] - p5_margin:
        reasons.append(
            f"precision@5 {candidate[P5]:.3f} < champion {champion[P5]:.3f} - {p5_margin}"
        )
    if candidate[P99] > champion[P99] * p99_ratio:
        reasons.append(
            f"embed p99 {candidate[P99]:.1f} ms > champion {champion[P99]:.1f} ms x {p99_ratio}"
        )
    return reasons


def _champion_exists(client: MlflowClient) -> bool:
    try:
        client.get_model_version_by_alias(MODEL_NAME, "champion")
        return True
    except MlflowException:
        return False


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", help="version to gate (default: the `candidate` alias)")
    p.add_argument("--p5-margin", type=float, default=0.01, help="allowed precision@5 drop")
    p.add_argument("--p99-ratio", type=float, default=1.2, help="allowed embed p99 slowdown")
    a = p.parse_args()

    from eval.evaluate import evaluate  # needs pandas; keep decide() importable without it

    qdrant = os.getenv("QDRANT_URL", "http://localhost:6333")
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("stylelens")
    client = MlflowClient()

    cand_path, cand_v = resolve(alias="candidate", version=a.candidate)
    if not _champion_exists(client):
        print(f"no champion yet: v{cand_v} passes by default")
        return 0
    champ_path, champ_v = resolve(alias="champion")
    if cand_v == champ_v:
        print(f"candidate is already champion (v{cand_v}); nothing to gate")
        return 0

    print(f"evaluating champion v{champ_v} and candidate v{cand_v} ...", flush=True)
    champ = evaluate(champ_path, f"catalog_v{champ_v}", qdrant)
    cand = evaluate(cand_path, f"catalog_v{cand_v}", qdrant)
    reasons = decide(champ, cand, a.p5_margin, a.p99_ratio)
    verdict = "fail" if reasons else "pass"

    print(f"\n{'metric':<16}{'champion v' + champ_v:>16}{'candidate v' + cand_v:>16}")
    for k in (P5, P99, "embed_p50_ms", "search_p99_ms"):
        print(f"{k:<16}{champ[k]:>16.3f}{cand[k]:>16.3f}")
    print(f"\ngate: {verdict.upper()}")
    for r in reasons:
        print(f"  - {r}")

    with mlflow.start_run(run_name=f"gate-v{cand_v}-vs-v{champ_v}"):
        mlflow.log_params(
            {
                "champion_version": champ_v,
                "candidate_version": cand_v,
                "p5_margin": a.p5_margin,
                "p99_ratio": a.p99_ratio,
                "verdict": verdict,
            }
        )
        mlflow.log_metrics({f"champion_{k}": v for k, v in champ.items()})
        mlflow.log_metrics({f"candidate_{k}": v for k, v in cand.items()})
    client.set_model_version_tag(MODEL_NAME, cand_v, "gate", verdict)
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
