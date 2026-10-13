# TODO

## Ship
- [ ] `aws login`, then `deploy/deploy_cost.sh` and `deploy/up.sh`.
- [ ] Spaceship: A record `ml` → Elastic IP from the up.sh output (TTL 300).
- [ ] `deploy/verify.sh` all green.
- [x] Push to GitHub (private).
- [x] Blog draft (`blog.md`). Proofread it, then make the repo public so the images render.

## Next
- [ ] Request logging without personal data (product, cost bucket, latency) for a usage view.
- [ ] Rate limiting at Caddy (needs a Caddy build with a rate-limit module) or in the app.
- [ ] Retrain workflow: a GitHub Action that runs train.py and opens a PR with new artifacts and
      their manifest diff.
- [ ] Add the wind-scheduling model as a second page (/wind), with a daily refresh timer.
- [ ] Optional: an "upload your own sales CSV" mode (needs NUTS on the server, or a queue).
