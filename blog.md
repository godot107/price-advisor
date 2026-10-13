# From Posterior to Production: Serving a Bayesian Price Advisor on My Own Domain

*How I turned a notebook model into a small web service at ml.willieman.com: storing the model
without pickle, choosing prices by expected margin, and letting two textbooks talk me out of
over-confident advice.*

---

Most of my modelling work ends in a notebook. This project's goal was the step after that: put a
model behind a URL where someone can use it, on infrastructure I'd be comfortable leaving running.

The model is the one from my [Thinking Bayesian](https://github.com/godot107/thinking-bayesian)
case studies: a hierarchical price-elasticity model for a 52-product retail catalogue. The app
answers one question:

> **For this product, at my unit cost, what price maximises expected monthly margin, and how sure
> are we that it beats today's price?**

![The Price Advisor page](https://raw.githubusercontent.com/godot107/price-advisor/main/docs/screenshot.png)

## 1. The model, in one paragraph

Demand is modelled on the log scale, so a 1% price change moves demand by a constant percentage
(the *elasticity*). Each product gets its own elasticity, but it's **partially pooled** toward its
category's average: a product with four months of data borrows strength from similar products,
and a product with two years mostly speaks for itself. It's fitted with NUTS in NumPyro. Before
the model can be exported it has to pass a convergence gate: R-hat ≤ 1.01, effective sample size
≥ 400, and zero divergences. The result isn't one number per product but **1,000 plausible values**
of each product's elasticity and demand level (the posterior draws).

## 2. Train heavy, serve light

The training stack (JAX, NumPyro) is far heavier than the serving job, which is just arithmetic:

```
margin(p) = (p − cost) × q_ref × (p / ref_price) ^ elasticity
```

evaluated for 1,000 draws × 121 candidate prices. That's a few milliseconds of numpy, so the
server never imports JAX. Training runs on my workstation; the server gets the draws as plain
arrays. That's why it fits on the smallest Graviton instance (a t4g.micro with 1 GB of RAM, about
$6 a month) and answers in about 11 ms.

## 3. Storing the model without pickle

The obvious way to ship a Python model is `pickle` or `joblib`. Both can run arbitrary code when
the file is loaded, so a tampered model file is a remote-code-execution bug. These posteriors are
just numbers, so they don't need that power at all.

| File | Contents |
|---|---|
| `model.safetensors` | Posterior draws: two 1,000 × 52 float32 tensors. [safetensors](https://github.com/huggingface/safetensors) is a JSON header plus raw bytes, with no code path. |
| `products.json`, `model_card.json` | Product metadata, training data hash, git commit, diagnostics, intended use |
| `manifest.json` | SHA-256 of each file above |

At startup, the app recomputes every hash and compares it with the manifest. It then checks tensor
shapes against the product list, the dtype, that every value is finite and that demand levels are
positive, and every product record's schema. **If anything fails, it refuses to start.** Tests
cover a single flipped byte and a structurally valid file full of NaNs.

That check caught a real bug on the first Docker run. safetensors writes its file readable only by
its owner, and the container runs as an unprivileged user. The app couldn't read its own model, so
it exited instead of serving something half-loaded. Failing closed did its job; the fix was a
`chmod` in the training script.

The served **model version** is the first 12 characters of the model file's SHA-256. It appears in
every API response and in the page footer, so any answer can be traced to the exact draws that
produced it.

## 4. Deciding by expected margin, honestly

For each candidate price, the app averages margin over all 1,000 draws and recommends the price
with the highest average. It also shows the **plug-in** price, which treats the best-guess
elasticity as certain, so you can see how much uncertainty moves the answer.

Then it gives one of three verdicts:

- **Switch:** the recommended price beats today's in at least 80% of draws.
- **Test:** it's better on average, but the data can't rule out that today's price is as good.
- **Edge:** the best price sits at the boundary of the prices this product has actually sold at.

With 676 product-months of observational data, **only 1 of 52 products earns "switch"**. That's
not a bug. A tool that recommended confident price changes from this much data would be the bug.

## 5. What two textbooks changed

Before shipping, I reviewed the design against Robert Phillips's *Pricing and Revenue
Optimization* and Treveil et al.'s *Introducing MLOps*. Three changes came out of it.

**Constant elasticity is a local model.** Phillips points out that under constant elasticity, an
inelastic product's profit keeps rising with price forever, and that "in real-world markets, price
elasticity typically increases with increasing price." I checked my own outputs: 22 of the 25
"edge" verdicts pointed **up**, driven by the posterior draws that are inelastic. The app already
refused to search beyond 120% of the highest observed price. Now it also tells the user that a
price increase is the optimistic direction.

**Test and learn instead of jumping.** Phillips's "learning-and-earning" approach moves toward the
optimum in small, measured steps when the response curve isn't known well. So every "test" or
"edge" answer now comes with a **suggested next test price**, at most 10% from today. "The data
can't tell" became "here's the experiment to run".

**Monitor at two levels.** *Introducing MLOps* separates resource monitoring (is the system alive?)
from performance monitoring (is the model still right?).
- **Resource level:** I added CloudWatch alarms that recover the instance onto new hardware if
  AWS's host fails, and reboot it if the OS hangs, for about 20 cents a month.
- **Performance level:** I can't monitor it honestly, because no sales come back to the app. The
  model card now says so ("static model, no live feedback"), next to its intended use: "decision
  support for list-price tests … not an automatic price".

## 6. Hosting on my own domain

```
workstation                       AWS
-----------                       ------------------------------------------------
train.py ──artifacts──▶           private S3 bucket (release, 14-day expiry)
  NumPyro + convergence gate        │  SSM Run Command (no SSH)
  safetensors + SHA-256             ▼
                                  EC2 t4g.micro + Elastic IP
                                    Caddy ── HTTPS (Let's Encrypt), security headers
                                    FastAPI ── numpy over posterior draws
browser ──── https://ml.willieman.com ───▶ Caddy
```

The choices that matter:
- **No SSH.** Port 22 is closed. Deploys and shell access go through AWS Systems Manager.
- **Least privilege.** The instance can read exactly one S3 object (the release). With the
  metadata-service hop limit set to 1, the container can't reach the instance's credentials at
  all. The app runs as a non-root user on a read-only filesystem.
- **Caddy for TLS.** It gets and renews the certificate automatically. It also sets HSTS, a
  same-origin content security policy, and a 16 KB request limit. Chart.js is vendored rather than
  loaded from a CDN.
- **Elastic IP.** The DNS record survives the instance being replaced. On teardown, the A record
  has to be deleted at the same time; a record pointing at a released IP is a subdomain-takeover
  risk.
- **Guardrails.** The deploy script refuses to run as the AWS root user. A $15 monthly budget
  alerts on the project's tag. CI runs the tests, builds the image and runs a
  [CloudBurn](https://github.com/towardsthecloud/cloudburn) cost scan of the CloudFormation
  templates.

Running cost is about **$10 a month**: the instance, its public IPv4 address and a 10 GB disk.

## 7. What it can't do

- **Prices weren't randomised.** If the retailer raised prices when demand was already strong, the
  elasticities are biased toward zero, and no prior fixes that.
- **Products are priced one at a time.** Substitutes in the same category would trade sales with
  each other.
- **The data has no costs.** Unit cost is an input: the default (60% of the typical price) is a
  placeholder.
- **It's static.** It won't notice when the world changes.

## What's next

- Feed results from real price tests back into training: the learn half of test-and-learn.
- A second page serving the ERCOT wind-scheduling model, with a daily data refresh.
- Request logging without personal data, so I can see how the tool is actually used.

Code: [github.com/godot107/price-advisor](https://github.com/godot107/price-advisor) ·
Design review notes: [docs/TEXTBOOK_REVIEW.md](https://github.com/godot107/price-advisor/blob/main/docs/TEXTBOOK_REVIEW.md)
