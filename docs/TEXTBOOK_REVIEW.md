# Design review against the textbook library

Reviewed on 2026-10-13 against Phillips, *Pricing and Revenue Optimization* (2nd ed., 2021) and
Treveil et al., *Introducing MLOps*. The modelling choices also follow the thinking-bayesian
review (McElreath; Martin, Kumar & Lao).

## Findings and changes

### 1. Constant elasticity is a local model, so upward moves are optimistic (high)
Phillips §3.3.3 (pp. 57–58) says constant-elasticity response is "problematic as a global
price-response function". With inelastic demand (|ε| < 1), profit rises without limit as price
rises, and "in real-world markets, price elasticity typically increases with increasing price".

**Measured here:**
- In 15 of 52 products, more than 20% of the posterior draws are inelastic.
- 37 of 52 recommendations raise the price.
- 22 of the 25 "edge" verdicts sit at the *top* of the trusted range.

**Already in place:** the price search is limited to 85–120% of the observed price range, and an
optimum on the boundary returns `edge` rather than an extrapolated price. These are the remedies
Phillips implies.

**Changed:**
- Responses carry `raises_price`, and the UI warns that upward moves are the optimistic direction.
- Product summaries report `p_inelastic` next to `p_elastic`.

### 2. Test and learn instead of jumping (medium)
Phillips §5.5 (pp. 106–108) describes the "learning-and-earning" approach: when the response curve
isn't known well, test demand at nearby prices and move a step δ at a time. A step that is too
large can overshoot and oscillate.

**Changed:** every response includes `suggested_test_price`. It is a move toward the
recommendation of at most 10% (`TEST_STEP`). The UI offers it whenever the verdict is "test" or
"edge". This turns the honest verdict ("the data can't tell") into something to act on.

### 3. Cross-price effects are ignored (medium, documented)
Phillips ch. 3 (pp. 53–54) on substitutes and complements, and ch. 6 on cannibalisation. Each
product is optimised on its own. Products in the same category are likely substitutes, so
repricing one shifts sales between them. Competitor price columns in the data (`comp_1..3`) are
also unused.

**Changed:** added to the UI's limits and to the model card's `known_limits`.

### 4. Monitoring at two levels (medium)
Treveil et al. ch. 7 (pp. 85–86) says to monitor both the *resource level* (is the system alive?)
and the *performance level* (is the model still right?).

- **Resource level:**
  - Before: Docker restart policy, a container health check, and a deploy-time smoke test
    (`verify.sh`).
  - Changed: CloudWatch alarms now **recover** the instance on a host failure and **reboot** it on
    an OS hang (`infra/ec2.yaml`, about $0.20 a month).
- **Performance level:** not possible here. There is no ground truth, because nobody's sales come
  back to the app. The book notes that the delay before ground truth arrives limits how often a
  model can usefully be retrained (p. 86). For pricing, that delay is at least one sales period
  after a price change.
  - Changed: the model card states `static model: trained on 2017-2018 data, no live feedback`.
  - Retraining from new test results is in TODO.
- **Feedback loop (p. 91):** if prices were set *by* this model and fed back into training, the
  training data would reflect the model's own choices. Randomised test prices (finding 2) are
  what keep retraining data informative.

### 5. Model versioning and lineage (low)
Treveil et al. pp. 58 and 79: a model is not just its parameters. Record the data, code and
environment that produced it.

**Changed:**
- `model_card.json` now records the training data's SHA-256 and the git commit of `train.py`.
- The served `model_version` is the first 12 hex characters of the safetensors SHA-256. It appears
  in `/api/model`, in every recommendation and in the page footer.

Note: NUTS on JAX CPU with parallel chains is not bit-for-bit reproducible across runs, even with a
fixed seed. A retrain produces a new version hash even when nothing meaningful changed. The
manifest records exactly what is served, which is what matters for auditing.

### 6. Documented intended use (low)
Treveil et al. p. 27: model documentation has to explain the choices made.

**Changed:** the model card has `intended_use` ("decision support for list-price tests … not an
automatic price"), `not_for` and `known_limits`, served at `/api/model`.

## Confirmed by the books
- **Log-log regression** for constant elasticity is the standard estimator (Phillips p. 57). It is
  used here with product and month effects.
- **Margin, not revenue,** is the objective (Phillips ch. 5).
- **CI/CD for model deployment** (Treveil ch. 6): tests and an image build in CI, a CloudBurn cost
  scan, and artifact integrity checked both before upload and at startup.
