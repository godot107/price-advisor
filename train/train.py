"""Fit the hierarchical elasticity model offline and export what the web app serves.

    python train/train.py [--csv path/to/retail_price.csv]

Runs on the workstation (NumPyro/JAX). The server never imports either: it receives posterior
draws as plain float32 tensors and does the decision maths with numpy. That keeps the image small
enough for a t4g.micro and makes inference a few milliseconds.

Artifacts (app/artifacts/), none of them executable:
    model.safetensors   posterior draws: beta, q_ref (draws x products, float32). safetensors is a
                        JSON header + raw bytes; loading it can't run code, unlike pickle/joblib.
    products.json       product metadata, in the same order as the tensor columns
    model_card.json     data, sampler settings, convergence diagnostics
    manifest.json       SHA-256 of each file above; the server refuses to start on a mismatch

Model (same as thinking-bayesian's pricing case, partial pooling):
    log q_it = alpha_i + gamma_t + beta_i * (log p_it - mean_i log p) + e_it
    beta_i = mu + tau_cat * z_cat[c(i)] + tau_prod * z_i
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpyro

numpyro.set_host_device_count(4)
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pandas as pd
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "artifacts"
CSV_CANDIDATES = [ROOT / "data" / "retail_price.csv",
                  ROOT.parent / "kaggle-projects" / "retail-pricing" / "data" / "raw" / "retail_price.csv"]
SEED, WARMUP, SAMPLES, CHAINS = 42, 1000, 1000, 4
SERVE_DRAWS = 1000            # draws shipped to the server (subsampled from 4000)


def load(path):
    raw = pd.read_csv(path)
    period = raw["year"] * 12 + raw["month"]          # integer month; avoids pandas 3 to_datetime
    df = pd.DataFrame({"product_id": raw["product_id"], "category": raw["product_category_name"],
                       "t": period - period.min(), "price": raw["unit_price"], "qty": raw["qty"]})
    df["log_p"], df["log_q"] = np.log(df["price"]), np.log(df["qty"])
    return df.sort_values(["product_id", "t"]).reset_index(drop=True)


def model(prod, cat_of_prod, t, x, n_t, log_q=None):
    n_prod, n_cat = len(cat_of_prod), int(cat_of_prod.max()) + 1
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    with numpyro.plate("products", n_prod):
        alpha = numpyro.sample("alpha", dist.Normal(3.0, 2.0))
    with numpyro.plate("periods", n_t):
        g_raw = numpyro.sample("g_raw", dist.Normal(0.0, 0.5))
    gamma = g_raw - g_raw.mean()
    mu = numpyro.sample("mu", dist.Normal(-1.0, 1.5))
    tau_cat = numpyro.sample("tau_cat", dist.HalfNormal(0.7))
    tau_prod = numpyro.sample("tau_prod", dist.HalfNormal(0.7))
    with numpyro.plate("categories", n_cat):
        z_c = numpyro.sample("z_c", dist.Normal(0.0, 1.0))
    with numpyro.plate("products", n_prod):
        z_i = numpyro.sample("z_i", dist.Normal(0.0, 1.0))
    beta = numpyro.deterministic("beta", mu + tau_cat * z_c[cat_of_prod] + tau_prod * z_i)
    with numpyro.plate("obs", len(x)):
        numpyro.sample("log_q", dist.Normal(alpha[prod] + gamma[t] + beta[prod] * x, sigma), obs=log_q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    a = ap.parse_args()
    path = Path(a.csv) if a.csv else next((p for p in CSV_CANDIDATES if p.exists()), None)
    if path is None or not path.exists():
        raise SystemExit("retail_price.csv not found. Fetch it with:\n  kaggle datasets download "
                         "-d suddharshan/retail-price-optimization -p data --unzip")
    data_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    df = load(path)
    prods = pd.Index(sorted(df["product_id"].unique()))
    cats = pd.Index(sorted(df["category"].unique()))
    first = df.groupby("product_id").first().reindex(prods)
    prod = prods.get_indexer(df["product_id"])
    cat_of_prod = cats.get_indexer(first["category"])
    t_codes, t_index = pd.factorize(df["t"], sort=True)
    mean_log_p = df.groupby("product_id")["log_p"].mean().reindex(prods)
    x = (df["log_p"] - df["product_id"].map(mean_log_p)).to_numpy()

    mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=WARMUP, num_samples=SAMPLES,
                num_chains=CHAINS, chain_method="parallel", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(SEED), extra_fields=("diverging",), prod=prod, cat_of_prod=cat_of_prod,
             t=t_codes, x=x, n_t=len(t_index), log_q=df["log_q"].to_numpy())
    s = summary(mcmc.get_samples(group_by_chain=True))
    diag = {"max_rhat": round(max(float(np.nanmax(v["r_hat"])) for v in s.values()), 4),
            "min_ess": round(min(float(np.nanmin(v["n_eff"])) for v in s.values()), 1),
            "divergences": int(np.sum(mcmc.get_extra_fields()["diverging"]))}
    diag["ok"] = diag["max_rhat"] <= 1.01 and diag["min_ess"] >= 400 and diag["divergences"] == 0
    print("diagnostics:", diag)
    if not diag["ok"]:
        raise SystemExit("posterior failed the convergence gate; not exporting")

    post = mcmc.get_samples()
    pick = np.random.default_rng(SEED).choice(len(post["beta"]), SERVE_DRAWS, replace=False)
    beta = np.asarray(post["beta"])[pick].astype(np.float32)                       # (D, P)
    # Monthly units at the product's reference (geometric-mean) price, average month.
    q_ref = np.exp(np.asarray(post["alpha"])[pick]).astype(np.float32)             # (D, P)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.npz").unlink(missing_ok=True)
    save_file({"beta": np.ascontiguousarray(beta), "q_ref": np.ascontiguousarray(q_ref)},
              OUT / "model.safetensors", metadata={"format": "price-advisor/1", "products": str(len(prods))})
    g = df.groupby("product_id")
    last = g.last().reindex(prods)
    products = [{"id": pid, "category": first.loc[pid, "category"],
                 "ref_price": round(float(np.exp(mean_log_p[pid])), 2),
                 "last_price": round(float(last.loc[pid, "price"]), 2),
                 "min_price": round(float(g["price"].min()[pid]), 2),
                 "max_price": round(float(g["price"].max()[pid]), 2),
                 "months": int(g.size()[pid]), "median_qty": float(g["qty"].median()[pid])}
                for pid in prods]
    (OUT / "products.json").write_text(json.dumps(products, indent=1))
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True).stdout.strip() or None
    except OSError:
        sha = None
    card = {"model": "hierarchical log-log demand, partial pooling by category (NumPyro NUTS)",
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "git_sha": sha,
            "intended_use": "Decision support for list-price tests on the 52 products in the training "
                            "data. Recommends a direction and a test step, not an automatic price.",
            "not_for": ["products outside the training data", "prices far outside each product's "
                        "observed range", "automated repricing without a test"],
            "known_limits": ["observational prices (possible endogeneity bias toward zero)",
                             "constant elasticity is local; upward moves are optimistic",
                             "no cross-price effects between substitutes", "no cost data (cost is an input)",
                             "static model: trained on 2017-2018 data, no live feedback"],
            "data": {"source": "Kaggle suddharshan/retail-price-optimization", "sha256": data_sha, "rows": len(df),
                     "products": len(prods), "categories": len(cats),
                     "months": int(df["t"].nunique())},
            "sampler": {"warmup": WARMUP, "samples": SAMPLES, "chains": CHAINS, "served_draws": SERVE_DRAWS},
            "diagnostics": diag,
            "pooled_elasticity_mean": round(float(np.asarray(post["mu"]).mean()), 3)}
    (OUT / "model_card.json").write_text(json.dumps(card, indent=1))
    files = ["model.safetensors", "products.json", "model_card.json"]
    manifest = {f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for f in [*files, "manifest.json"]:
        (OUT / f).chmod(0o644)       # safetensors writes 0600; the container's app user must read it
    print(f"exported {len(prods)} products, {SERVE_DRAWS} draws -> {OUT}")


if __name__ == "__main__":
    main()
