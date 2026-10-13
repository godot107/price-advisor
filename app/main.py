"""FastAPI service: JSON API under /api, the single-page UI at /."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import advisor

STATIC = Path(__file__).resolve().parent / "static"
MODEL = advisor.load()

app = FastAPI(title="Price Advisor", version="1.0",
              description="Bayesian price recommendations from a hierarchical elasticity model.",
              docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")


@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"ok": True}


@app.get("/api/model")
def model_card():
    """Training data, sampler settings, diagnostics, intended use and the served model version."""
    return {**MODEL.card, "model_version": MODEL.version}


@app.get("/api/products")
def products():
    return [advisor.summarize(MODEL, i) for i in range(len(MODEL.products))]


@app.get("/api/products/{product_id}")
def product(product_id: str):
    i = MODEL.index.get(product_id)
    if i is None:
        raise HTTPException(404, "unknown product")
    return advisor.summarize(MODEL, i)


@app.get("/api/recommend")
def recommend(product_id: str = Query(..., max_length=64),
              unit_cost: float | None = Query(None, gt=0, le=1e6, description="default: 60% of the reference price"),
              current_price: float | None = Query(None, gt=0, le=1e6, description="default: last observed price")):
    try:
        return advisor.recommend(MODEL, product_id, unit_cost, current_price)
    except KeyError:
        raise HTTPException(404, "unknown product")
    except ValueError as e:
        raise HTTPException(422, str(e))


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
