# price-advisor

A Bayesian retail price advisor served on the web at **https://ml.willieman.com** (EC2 + Caddy).
Pick a product and a unit cost. The app returns the price with the highest *expected* monthly margin
over the posterior, the chance it beats today's price, and a switch / test / edge verdict.
The model is the partial-pooling elasticity model from thinking-bayesian, trained offline on the
public Suddharshan retail panel (Kaggle).

## Layout

- `train/train.py`: fits the model with NumPyro, applies the convergence gate, and exports
  `app/artifacts/`. Run it with the thinking-bayesian venv, or any env with `train/requirements-train.txt`.
- `app/`: FastAPI (`main.py`), pure-numpy decision logic (`advisor.py`), static UI (`static/`,
  Chart.js vendored, no CDN), and the `Dockerfile`.
- `compose.yaml` + `Caddyfile`: app + Caddy (TLS, security headers, 16 KB body limit).
- `infra/ec2.yaml`: EC2 t4g.micro, Elastic IP, SSM role, private release bucket. `infra/cost.yaml`
  is a $15/month budget on `project=price-advisor`.
- `deploy/`: `deploy_cost.sh` (once), `up.sh`, `verify.sh`, `down.sh`.

## Run

```bash
source .venv/bin/activate            # pip install -r app/requirements.txt httpx pytest
pytest -q                            # 13 tests
cd app && uvicorn main:app --reload  # http://127.0.0.1:8000

HTTP_PORT=8088 HTTPS_PORT=8443 docker compose -p pa-local up -d --build   # full stack locally (:443 is busy here)

../thinking-bayesian/.venv/bin/python train/train.py                       # retrain -> app/artifacts/

aws login                            # as WillieMaize, never root (scripts refuse root)
deploy/deploy_cost.sh                # once
deploy/up.sh                         # create/update + deploy; prints the DNS A record
deploy/verify.sh                     # smoke test the live site
deploy/down.sh                       # delete everything, then delete the Spaceship A record
cloudburn scan infra --config .cloudburn.yml
```

## Key decisions

- **No pickle anywhere.** Posterior draws are `model.safetensors`: a JSON header plus raw float32
  bytes, so loading can't execute code. Metadata is JSON. `manifest.json` holds SHA-256 hashes.
  `advisor.load` refuses to start if a hash, shape, dtype, finiteness or schema check fails.
- **Train offline, serve draws.** The server has no JAX or NumPyro. A request is about 10 ms of numpy
  over 1,000 draws × 121 prices. The image is small and the instance is a t4g.micro.
- **Trusted range.** Prices are searched only from 85% of the lowest to 120% of the highest observed
  price. An optimum on the boundary returns `advice: edge`, never a far extrapolation.
- **Honest verdicts.** "switch" requires P(better than today) ≥ 0.8. Most products return "test",
  which is correct for 676 rows of observational data.
- **Hosting.** No SSH (SSM only), IMDSv2 with hop limit 1 (containers can't reach instance
  credentials), a read-only container running as a non-root user, the instance role can only *read*
  `release.tgz`, and standard CPU credits. The Elastic IP keeps DNS stable across replacements.
- **Teardown** deletes the Elastic IP. Delete the Spaceship `ml` A record at the same time, or the
  record dangles and the subdomain can be taken over.
- **Textbook review** (`docs/TEXTBOOK_REVIEW.md`, Phillips + Treveil et al.):
  - Upward moves are flagged as optimistic, because constant elasticity is a local model.
  - Every answer includes a bounded test step (at most 10%), following Phillips's learn-and-earn method.
  - The model version (SHA-256 prefix), training data hash and git sha are recorded.
  - CloudWatch alarms recover or reboot the instance.
- Tags follow `shared/TAGGING.md` (`project=price-advisor`, `environment=prod`, `component=app`).
