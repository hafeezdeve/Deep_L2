"""FastAPI service for on-demand originality scoring.

Endpoints:
  GET  /health        : liveness + whether a fitted model is loaded
  POST /score         : score one or more repo URLs on the fly
  GET  /metrics       : minimal request counters for monitoring

The service loads a persisted scorer state if present. If a repo's features
cannot be fetched live, it still returns a conservative score rather than 500.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..features.extractor import FeatureExtractor
from ..model.scorer import OriginalityScorer
from ..utils.common import load_config, setup_logging

logger = setup_logging()

config = load_config()
app = FastAPI(
    title="Originality Scoring API",
    description="Gitcoin GR24 Level II - repo originality (reliance on dependencies).",
    version="1.0.0",
)

_STATE: dict[str, Any] = {"scorer": None, "extractor": None, "requests": 0, "errors": 0}


@app.on_event("startup")
def _load_model() -> None:
    _STATE["extractor"] = FeatureExtractor(config)
    model_path = Path(config["paths"]["model"])
    if model_path.is_file():
        payload = joblib.load(model_path)
        _STATE["scorer"] = OriginalityScorer.from_dict(payload, config)
        logger.info("Loaded fitted scorer from %s", model_path)
    else:
        logger.warning("No fitted model at %s; /score will return 503.", model_path)


class ScoreRequest(BaseModel):
    repos: list[str] = Field(..., min_length=1, description="GitHub repo URLs or slugs.")


class ScoreItem(BaseModel):
    repo: str
    originality: float


class ScoreResponse(BaseModel):
    results: list[ScoreItem]


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _STATE["scorer"] is not None,
    }


@app.get("/metrics")
def metrics() -> dict[str, int]:
    return {"requests": _STATE["requests"], "errors": _STATE["errors"]}


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    _STATE["requests"] += 1
    scorer: OriginalityScorer | None = _STATE["scorer"]
    extractor: FeatureExtractor | None = _STATE["extractor"]
    if scorer is None or extractor is None:
        _STATE["errors"] += 1
        raise HTTPException(status_code=503, detail="Model not loaded. Train first.")

    rows = []
    for url in request.repos:
        try:
            rows.append(extractor.extract(url).as_row())
        except Exception as exc:  # noqa: BLE001
            logger.error("Live extraction failed for %s: %s", url, exc)
            _STATE["errors"] += 1
            rows.append({
                "repo": url.strip(), "direct_deps": 0, "transitive_deps": 0,
                "graph_depth": 0, "own_code_bytes": 0, "num_languages": 0,
                "primary_language_share": 0.0, "publishes_package": 0,
                "resolvable": 0, "deps_dev_stars": 0, "code_per_dep": 0.0,
                "transitive_ratio": 0.0,
            })

    features = pd.DataFrame(rows)
    scored = scorer.score(features)
    results = [
        ScoreItem(repo=str(r.repo), originality=float(r.originality))
        for r in scored.itertuples(index=False)
    ]
    return ScoreResponse(results=results)
