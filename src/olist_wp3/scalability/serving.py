"""Minimal local scoring service for the concurrency simulation (not the production service: production
runs on ECS Fargate with an ElastiCache/Redis feature store, as designed in WP2).

Run with:  uvicorn olist_wp3.scalability.serving:app --workers 1

Out-of-time test orders are loaded once into memory and stand in for the WP2 Redis feature store.
Two endpoints score the same order with the same model:
  * /score/{order_id}          fast path: pre-encoded vector, dot product + sigmoid + Platt.
  * /score_sklearn/{order_id}  slow path: sklearn Pipeline.predict_proba on a one-row DataFrame.
Both return P(late) after Platt calibration and the Policy D ranking key P(late) x freight.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from olist_wp3.config import ALL_CHECKOUT_FEATURES, GOLD_PATH, OUT_DIR, TEST_START

EPS = 1e-6


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-z))


class ScoringService:
    """Holds the winning model, its Platt calibrator and an in-memory feature store."""

    def __init__(self) -> None:
        art = joblib.load(OUT_DIR / "best_model_artifacts.joblib")
        self.pipeline = art["winner_late_model"]
        platt = art["winner_late_calibrators"]["platt"]
        self.platt_a, self.platt_b = float(platt.coef_[0][0]), float(platt.intercept_[0])

        # freight_value_brl (needed for expected loss) is already one of the checkout features.
        gold = pd.read_parquet(GOLD_PATH, columns=["order_id", "order_purchase_timestamp"] + ALL_CHECKOUT_FEATURES)
        test = gold[gold["order_purchase_timestamp"] >= TEST_START].reset_index(drop=True)
        self.order_ids: list[str] = test["order_id"].tolist()
        self.index = {oid: i for i, oid in enumerate(self.order_ids)}
        self.freight = test["freight_value_brl"].to_numpy(dtype=float)
        # Raw feature records, as a feature store would return them (slow path builds a DataFrame from one).
        self.records = test[ALL_CHECKOUT_FEATURES].to_dict(orient="records")
        # Pre-encoded dense vectors (fast path): encoding is deterministic, so it is done once offline.
        enc = self.pipeline.named_steps["pre"].transform(test[ALL_CHECKOUT_FEATURES])
        self.X = np.asarray(enc.toarray() if hasattr(enc, "toarray") else enc, dtype=np.float64)
        clf = self.pipeline.named_steps["clf"]
        self.w, self.b = clf.coef_[0].astype(np.float64), float(clf.intercept_[0])

    def _platt(self, p_raw: float) -> float:
        p = min(max(p_raw, EPS), 1.0 - EPS)
        return float(_sigmoid(self.platt_a * np.log(p / (1.0 - p)) + self.platt_b))

    def _response(self, order_id: str, i: int, p_raw: float) -> dict:
        p = self._platt(p_raw)
        return {"order_id": order_id, "p_late": p, "expected_loss": p * float(self.freight[i])}

    def score_fast(self, order_id: str) -> dict:
        i = self.index[order_id]
        return self._response(order_id, i, float(_sigmoid(float(self.X[i] @ self.w) + self.b)))

    def score_sklearn(self, order_id: str) -> dict:
        i = self.index[order_id]
        row = pd.DataFrame.from_records([self.records[i]], columns=ALL_CHECKOUT_FEATURES)
        return self._response(order_id, i, float(self.pipeline.predict_proba(row)[0, 1]))


_service: ScoringService | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _service
    _service = ScoringService()
    yield


app = FastAPI(title="Olist late-delivery scoring (benchmark)", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "orders": len(_service.order_ids) if _service else 0}


@app.post("/score/{order_id}")
async def score(order_id: str) -> dict:
    # CPU work of a few microseconds: run inline on the event loop.
    try:
        return _service.score_fast(order_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown order_id")


@app.post("/score_sklearn/{order_id}")
def score_sklearn(order_id: str) -> dict:
    # Blocking work of several ms: a sync handler runs in FastAPI's thread pool, off the event loop.
    try:
        return _service.score_sklearn(order_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown order_id")
