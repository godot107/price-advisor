"""Price recommendation from posterior draws. Pure numpy: no JAX, no NumPyro on the server.

Demand for product i at price p, per posterior draw d:
    q_d(p) = q_ref_d * (p / ref_price) ** beta_d          (monthly units, average month)
    margin_d(p) = (p - unit_cost) * q_d(p)

The recommendation maximises *expected* margin over the draws (the Bayes decision), and is
compared with the plug-in price that treats the posterior-mean elasticity as known.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
GRID_POINTS = 121
# Only recommend near prices the product has actually sold at: the log-log curve is a local
# approximation, and far outside the observed range it is extrapolation, not evidence.
RANGE_BELOW, RANGE_ABOVE = 0.85, 1.20
CONFIDENT = 0.8        # P(recommended beats current) needed to say "switch" rather than "test"
# Test-and-learn (Phillips, Pricing and Revenue Optimization, sec. 5.5): when the evidence isn't
# decisive, move toward the recommendation in a small step and measure, rather than jumping.
TEST_STEP = 0.10       # max relative price change suggested for one test
ARTIFACT_FILES = ("model.safetensors", "products.json", "model_card.json")
PRODUCT_KEYS = {"id", "category", "ref_price", "last_price", "min_price", "max_price", "months", "median_qty"}


@dataclass(frozen=True)
class Model:
    beta: np.ndarray          # (draws, products)
    q_ref: np.ndarray         # (draws, products)
    products: list[dict]
    card: dict

    version: str = ""         # first 12 hex of the safetensors SHA-256

    @property
    def index(self) -> dict[str, int]:
        return {p["id"]: i for i, p in enumerate(self.products)}


def verify(path: Path = ARTIFACTS) -> None:
    """Fail closed unless every artifact matches the SHA-256 recorded at training time."""
    manifest = json.loads((path / "manifest.json").read_text())
    for name in ARTIFACT_FILES:
        digest = hashlib.sha256((path / name).read_bytes()).hexdigest()
        if manifest.get(name) != digest:
            raise ValueError(f"artifact {name} does not match manifest.json; refusing to load")


def load(path: Path = ARTIFACTS, check: bool = True) -> Model:
    """Load posterior draws without pickle: safetensors (raw tensors) + JSON, then validate."""
    if check:
        verify(path)
    tensors = load_file(path / "model.safetensors")
    products = json.loads((path / "products.json").read_text())
    card = json.loads((path / "model_card.json").read_text())
    beta, q_ref = tensors["beta"], tensors["q_ref"]
    if beta.ndim != 2 or beta.shape != q_ref.shape or beta.shape[1] != len(products):
        raise ValueError("tensor shapes don't match products.json")
    if beta.dtype != np.float32 or not (np.all(np.isfinite(beta)) and np.all(q_ref > 0)):
        raise ValueError("tensors must be finite float32 with positive demand levels")
    for p in products:
        if set(p) != PRODUCT_KEYS or not 0 < p["min_price"] <= p["max_price"]:
            raise ValueError(f"malformed product record: {p.get('id')!r}")
    version = json.loads((path / "manifest.json").read_text()).get("model.safetensors", "")[:12]
    return Model(beta=beta.astype(np.float64), q_ref=q_ref.astype(np.float64), products=products,
                 card=card, version=version)


def summarize(model: Model, i: int) -> dict:
    b = model.beta[:, i]
    lo, hi = np.quantile(b, [0.05, 0.95])
    return {**model.products[i], "elasticity_mean": float(b.mean()),
            "elasticity_90ci": [float(lo), float(hi)], "p_elastic": float(np.mean(b < -1)),
            "p_inelastic": float(np.mean(b > -1))}


def price_grid(prod: dict, unit_cost: float, n: int = GRID_POINTS) -> np.ndarray:
    lo = max(RANGE_BELOW * prod["min_price"], unit_cost * 1.01)
    hi = RANGE_ABOVE * prod["max_price"]
    if lo >= hi:
        raise ValueError("unit cost is above every price this product could sensibly sell at")
    return np.linspace(lo, hi, n)


def margin_draws(model: Model, i: int, prices: np.ndarray, unit_cost: float) -> np.ndarray:
    """(draws, prices) monthly margin."""
    p = np.asarray(prices, dtype=float)[None, :]
    ref = model.products[i]["ref_price"]
    q = model.q_ref[:, i, None] * (p / ref) ** model.beta[:, i, None]
    return (p - unit_cost) * q


def recommend(model: Model, product_id: str, unit_cost: float | None = None,
              current_price: float | None = None) -> dict:
    idx = model.index
    if product_id not in idx:
        raise KeyError(product_id)
    i = idx[product_id]
    prod = model.products[i]
    unit_cost = float(unit_cost) if unit_cost is not None else round(0.6 * prod["ref_price"], 2)
    current = float(current_price) if current_price is not None else prod["last_price"]
    if unit_cost <= 0 or current <= 0:
        raise ValueError("prices and costs must be positive")

    grid = price_grid(prod, unit_cost)
    m = margin_draws(model, i, grid, unit_cost)
    expected = m.mean(0)
    k = int(expected.argmax())
    bayes_price = float(grid[k])

    # Plug-in: posterior-mean elasticity and demand level treated as known.
    b_hat, q_hat = model.beta[:, i].mean(), model.q_ref[:, i].mean()
    plug_curve = (grid - unit_cost) * q_hat * (grid / prod["ref_price"]) ** b_hat
    plugin_price = float(grid[int(plug_curve.argmax())])

    m_cur = margin_draws(model, i, np.array([current]), unit_cost)[:, 0]
    gain = m[:, k] - m_cur
    p_better = float(np.mean(gain > 0))
    at_edge = k in (0, len(grid) - 1)
    if at_edge:
        advice = "edge"       # optimum is at the boundary of the trusted range: test, don't jump
    elif p_better >= CONFIDENT:
        advice = "switch"
    else:
        advice = "test"
    lo, hi = np.quantile(m, [0.05, 0.95], axis=0)
    # Constant elasticity is a *local* model (Phillips sec. 3.3.3): with an inelastic draw
    # (beta > -1) margin rises without bound in price, and real demand grows more price-sensitive
    # as price rises. So upward moves are the optimistic direction; the response says so.
    raises = bayes_price > current
    step = min(abs(bayes_price - current), TEST_STEP * current)
    test_price = round(current + (step if raises else -step), 2)
    return {"product": summarize(model, i), "unit_cost": unit_cost, "current_price": current,
            "model_version": model.version,
            "suggested_test_price": test_price, "raises_price": bool(raises),
            "recommended_price": round(bayes_price, 2), "plugin_price": round(plugin_price, 2),
            "expected_margin_current": float(m_cur.mean()),
            "expected_margin_recommended": float(expected[k]),
            "expected_gain": float(gain.mean()), "gain_90ci": [float(x) for x in np.quantile(gain, [0.05, 0.95])],
            "p_better_than_current": p_better, "advice": advice,
            "curve": {"price": grid.round(2).tolist(), "mean": expected.round(2).tolist(),
                      "p05": lo.round(2).tolist(), "p95": hi.round(2).tolist()}}
