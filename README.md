# Price Advisor

**Live:** https://ml.willieman.com · **API docs:** https://ml.willieman.com/api/docs

A small web service that answers a retail pricing question with honest uncertainty: *how
price-sensitive is this product, and what price maximises expected margin?*

![Price Advisor](docs/screenshot.png)

Write-up: [blog.md](blog.md).

## What it does

1. **Model (offline).** Log-log demand per product with month effects. Each product's price
   elasticity is *partially pooled* toward its category, so products with only a few months of
   data borrow strength from similar ones. Fitted with NUTS in NumPyro. It must pass a convergence
   gate (R-hat ≤ 1.01, ESS ≥ 400, no divergences) before it can be exported.
2. **Decision (per request).** For each candidate price, margin `(p − cost) × demand(p)` is
   averaged over 1,000 posterior draws, and the price with the highest average is recommended. The
   app also shows the plug-in price, which treats the best-guess elasticity as certain, so you can
   see how much uncertainty moves the answer.
3. **Verdict.** *Switch* if the recommendation beats today's price in at least 80% of posterior
   draws. *Test* if it's better on average but not reliably. *Edge* if the optimum sits at the
   boundary of the prices the product has actually sold at.

## Architecture

```
workstation                       AWS (us-east-1)
-----------                       ---------------------------------------------------
train/train.py  ──artifacts──▶    S3 (private release bucket, 14-day expiry)
  NumPyro NUTS                      │  SSM Run Command (no SSH)
  convergence gate                  ▼
  safetensors + SHA-256           EC2 t4g.micro (Graviton) + Elastic IP
                                    Docker Compose:
                                      Caddy  ── HTTPS (Let's Encrypt), security headers
                                      FastAPI ── numpy over posterior draws (~10 ms)
browser ──── https://ml.willieman.com ───▶ Caddy
```

## How the model is stored and loaded (no pickle)

| File | Contents | Why it's safe to load |
|---|---|---|
| `model.safetensors` | Posterior draws: `beta` (elasticity) and `q_ref` (demand level), 1,000 × 52 float32 each | safetensors is a JSON header plus raw bytes. There is no code path to execute, unlike pickle or joblib. |
| `products.json` | Product metadata, in tensor-column order | Plain JSON |
| `model_card.json` | Data source, sampler settings, diagnostics | Plain JSON |
| `manifest.json` | SHA-256 of each file above | Integrity check |

At startup `advisor.load` checks every hash against the manifest. It then checks tensor shapes
against the product list, dtype (float32), that every value is finite and that demand levels are
positive, and every product record's schema. If anything fails, the app **refuses to start** rather
than serving a corrupted or swapped model. Tests cover both a single flipped byte and a well-formed
file containing NaNs. The artifacts are baked into a read-only container that runs as a non-root
user.

## Run locally

```bash
python3 -m venv .venv && .venv/bin/pip install -r app/requirements.txt httpx pytest
.venv/bin/pytest -q
cd app && ../.venv/bin/uvicorn main:app --reload        # http://127.0.0.1:8000
```

## Deploy

```bash
aws login
deploy/deploy_cost.sh      # once: $15/month budget alert on the project tag
deploy/up.sh               # creates the stack, uploads, deploys; prints the A record to set
deploy/verify.sh           # health, API, validation, HTTPS redirect, HSTS/CSP, certificate
deploy/down.sh             # delete it all (then delete the DNS record)
```

Running cost is about $10 a month: t4g.micro ~$6.10, public IPv4 ~$3.65, 10 GB gp3 ~$0.80.

## Design review

Reviewed against Phillips, *Pricing and Revenue Optimization*, and Treveil et al., *Introducing
MLOps* (full notes in [docs/TEXTBOOK_REVIEW.md](docs/TEXTBOOK_REVIEW.md)). The review led to five
changes:
- Upward price moves are flagged as optimistic. Constant elasticity is only a local model, and 22
  of the 25 "edge" verdicts point up.
- Every answer includes a bounded test step of at most 10% (test-and-learn).
- Cross-price effects are documented as a limit.
- The instance auto-recovers and auto-reboots.
- The model version, data hash and git commit are recorded with an intended-use statement.

## Limits

- 676 product-months of public Kaggle data, with observational prices. If prices were raised when
  demand was already high, the elasticities are biased toward zero. A prior is not an
  instrument.
- The source has no cost data, so the default unit cost (60% of the typical price) is an
  assumption. Enter your own.
- Each product is priced on its own; substitutes within a category aren't modelled.
- It's a static model with no live feedback, so it can't detect its own drift.
- Most products come back as "test". That's the honest answer for this much data.
