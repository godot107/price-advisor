"use strict";
const $ = (id) => document.getElementById(id);
const money = (x) => (x < 0 ? "−$" : "$") +
  Math.abs(Number(x)).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const pct = (x) => Math.round(100 * x) + "%";
let products = {};
let chart = null;

const ADVICE = {
  switch: "Switch: the recommended price beats today's price in at least 80% of plausible scenarios.",
  test: "Test before switching: expected margin is higher at the recommended price, but the data can't rule out that today's price is as good. Run a price test on this product.",
  edge: "The best price sits at the edge of the range this product has actually sold at. The model can't see beyond it, so test a step in that direction rather than jumping.",
};

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

function fillDefaults() {
  const p = products[$("product").value];
  $("cost").value = (0.6 * p.ref_price).toFixed(2);
  $("current").value = p.last_price.toFixed(2);
}

async function loadProducts() {
  const res = await fetch("/api/products");
  const list = await res.json();
  const groups = {};
  for (const p of list) {
    products[p.id] = p;
    (groups[p.category] ||= []).push(p);
  }
  const sel = $("product");
  for (const cat of Object.keys(groups).sort()) {
    const og = document.createElement("optgroup");
    og.label = cat.replaceAll("_", " ");
    for (const p of groups[cat]) {
      const o = document.createElement("option");
      o.value = p.id;
      o.textContent = `${p.id}  (${p.months} months, sold ${money(p.min_price)}–${money(p.max_price)})`;
      og.appendChild(o);
    }
    sel.appendChild(og);
  }
  fillDefaults();
}

async function loadCard() {
  const c = await (await fetch("/api/model")).json();
  const d = c.diagnostics;
  $("card").textContent = `Model ${c.model_version}, trained ${c.trained_at} on ${c.data.rows} rows (${c.data.products} products, ` +
    `${c.data.categories} categories). Convergence: max R-hat ${d.max_rhat}, min ESS ${Math.round(d.min_ess)}, ` +
    `${d.divergences} divergences.`;
}

function draw(r) {
  const c = r.curve;
  const css = getComputedStyle(document.documentElement);
  const accent = css.getPropertyValue("--accent").trim();
  const band = css.getPropertyValue("--band").trim();
  const muted = css.getPropertyValue("--muted").trim();
  const line = css.getPropertyValue("--line").trim();
  const marker = (x, color, label) => ({
    label, data: [{ x, y: Math.min(...c.p05) }, { x, y: Math.max(...c.p95) }],
    borderColor: color, borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0, showLine: true,
  });
  const datasets = [
    { label: "90% band (low)", data: c.price.map((x, i) => ({ x, y: c.p05[i] })), borderWidth: 0, pointRadius: 0 },
    { label: "90% band", data: c.price.map((x, i) => ({ x, y: c.p95[i] })), borderWidth: 0, pointRadius: 0,
      backgroundColor: band, fill: "-1" },
    { label: "Expected monthly margin", data: c.price.map((x, i) => ({ x, y: c.mean[i] })),
      borderColor: accent, borderWidth: 2.5, pointRadius: 0 },
    marker(r.recommended_price, accent, "Recommended"),
    marker(r.current_price, muted, "Today's price"),
  ];
  if (chart) chart.destroy();
  chart = new Chart($("chart"), {
    type: "line",
    data: { datasets },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      scales: {
        x: { type: "linear", min: c.price[0], max: c.price[c.price.length - 1], title: { display: true, text: "price ($)", color: muted }, ticks: { color: muted }, grid: { color: line } },
        y: { title: { display: true, text: "monthly margin ($)", color: muted }, ticks: { color: muted }, grid: { color: line } },
      },
      plugins: {
        legend: { labels: { color: muted, filter: (i) => i.text !== "90% band (low)" } },
        tooltip: { callbacks: { label: (ctx) => `${ctx.dataset.label}: ${money(ctx.parsed.y)}` } },
      },
    },
  });
}

async function run() {
  showError("");
  const qs = new URLSearchParams({ product_id: $("product").value });
  if ($("cost").value) qs.set("unit_cost", $("cost").value);
  if ($("current").value) qs.set("current_price", $("current").value);
  const res = await fetch("/api/recommend?" + qs);
  const r = await res.json();
  if (!res.ok) {
    const d = r.detail;
    showError(typeof d === "string" ? d : "Check the inputs: cost and price must be positive numbers.");
    $("result").hidden = true;
    return;
  }
  const e = r.product;
  $("rec").textContent = money(r.recommended_price);
  $("rec-sub").textContent = `today ${money(r.current_price)} · plug-in ${money(r.plugin_price)}`;
  $("margin").textContent = money(r.expected_margin_recommended);
  $("margin-sub").textContent = `today ${money(r.expected_margin_current)} · gain 90%: ${money(r.gain_90ci[0])} to ${money(r.gain_90ci[1])}`;
  $("pbetter").textContent = pct(r.p_better_than_current);
  $("pbetter-sub").textContent = "share of posterior draws";
  $("elast").textContent = e.elasticity_mean.toFixed(2);
  $("elast-sub").textContent = `90%: ${e.elasticity_90ci[0].toFixed(2)} to ${e.elasticity_90ci[1].toFixed(2)} · P(elastic) ${pct(e.p_elastic)}`;
  let advice = ADVICE[r.advice];
  if (r.advice !== "switch" && r.suggested_test_price !== r.current_price) {
    advice += ` Suggested next test: ${money(r.suggested_test_price)} (a step of at most 10%).`;
  }
  if (r.raises_price) {
    advice += " Price increases are the optimistic direction: this model holds price sensitivity constant, " +
      "but real demand usually gets more sensitive as price rises.";
  }
  $("advice").textContent = advice;
  $("advice").className = "advice " + r.advice;
  $("result").hidden = false;
  draw(r);
}

$("product").addEventListener("change", () => { fillDefaults(); run(); });
$("go").addEventListener("click", run);
for (const id of ["cost", "current"]) $(id).addEventListener("keydown", (ev) => { if (ev.key === "Enter") run(); });

loadProducts().then(run).catch(() => showError("Could not load products."));
loadCard().catch(() => {});
