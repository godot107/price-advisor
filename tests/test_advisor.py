import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import advisor  # noqa: E402


def toy(tmp_path, beta, q_ref=100.0, draws=400, price=10.0):
    """A one-product model whose posterior is a point mass (or a given array) on beta."""
    from safetensors.numpy import save_file
    b = (np.full((draws, 1), beta) if np.isscalar(beta) else np.asarray(beta)[:, None]).astype(np.float32)
    save_file({"beta": b, "q_ref": np.full_like(b, q_ref)}, tmp_path / "model.safetensors")
    (tmp_path / "products.json").write_text(json.dumps([{
        "id": "p1", "category": "c", "ref_price": price, "last_price": price,
        "min_price": 0.5 * price, "max_price": 2.0 * price, "months": 12, "median_qty": q_ref}]))
    (tmp_path / "model_card.json").write_text("{}")
    sign(tmp_path)
    return advisor.load(tmp_path)


def sign(path):
    (path / "manifest.json").write_text(json.dumps(
        {f: hashlib.sha256((path / f).read_bytes()).hexdigest() for f in advisor.ARTIFACT_FILES}))


def test_point_posterior_recovers_closed_form(tmp_path):
    # Constant elasticity: p* = c * beta / (beta + 1) = 6 * 3 / 2 = 9
    m = toy(tmp_path, -3.0)
    r = advisor.recommend(m, "p1", unit_cost=6.0)
    assert r["recommended_price"] == pytest.approx(9.0, abs=0.15)
    assert r["recommended_price"] == pytest.approx(r["plugin_price"], abs=0.01)


def test_uncertainty_moves_the_bayes_price_off_the_plugin(tmp_path):
    rng = np.random.default_rng(0)
    m = toy(tmp_path, rng.normal(-1.6, 0.5, 2000))
    r = advisor.recommend(m, "p1", unit_cost=6.0)
    assert r["recommended_price"] != r["plugin_price"]


def test_grid_stays_inside_trusted_range(tmp_path):
    m = toy(tmp_path, -1.05)          # nearly unit-elastic: the unconstrained optimum is huge
    r = advisor.recommend(m, "p1", unit_cost=6.0)
    assert r["recommended_price"] <= advisor.RANGE_ABOVE * 20.0 + 1e-9
    assert r["advice"] == "edge"


def test_cost_above_range_is_rejected(tmp_path):
    m = toy(tmp_path, -3.0)
    with pytest.raises(ValueError):
        advisor.recommend(m, "p1", unit_cost=1000.0)


def test_unknown_product(tmp_path):
    with pytest.raises(KeyError):
        advisor.recommend(toy(tmp_path, -3.0), "nope")


def test_shipped_artifacts_load_and_are_consistent():
    m = advisor.load()
    assert m.beta.shape == m.q_ref.shape and m.beta.shape[1] == len(m.products)
    assert m.card["diagnostics"]["ok"] is True
    assert np.all(np.isfinite(m.beta)) and np.all(m.q_ref > 0)


def test_tampered_artifact_is_refused(tmp_path):
    toy(tmp_path, -3.0)
    with open(tmp_path / "model.safetensors", "r+b") as f:     # flip one byte of tensor data
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 0xFF]))
    with pytest.raises(ValueError, match="manifest"):
        advisor.load(tmp_path)


def test_malformed_tensors_are_refused(tmp_path):
    toy(tmp_path, -3.0)
    from safetensors.numpy import save_file
    save_file({"beta": np.full((10, 1), np.nan, np.float32), "q_ref": np.ones((10, 1), np.float32)},
              tmp_path / "model.safetensors")
    sign(tmp_path)
    with pytest.raises(ValueError, match="finite"):
        advisor.load(tmp_path)


def test_test_step_is_bounded_and_points_toward_recommendation(tmp_path):
    m = toy(tmp_path, -1.05)          # optimum far above current: step must be capped at 10%
    r = advisor.recommend(m, "p1", unit_cost=6.0)
    assert r["raises_price"] is True
    assert r["suggested_test_price"] == pytest.approx(11.0, abs=0.01)


def test_model_version_is_manifest_hash_prefix(tmp_path):
    m = toy(tmp_path, -3.0)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert m.version == manifest["model.safetensors"][:12]
    assert advisor.recommend(m, "p1", unit_cost=6.0)["model_version"] == m.version
