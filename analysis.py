"""Bayesian supply-chain analysis of 7,030 real international medicine shipments (USAID SCMS, 2006-2015).

Three linked models, all partially pooled across destination countries and with a year trend:
  1. Lead time  - days from purchase order to delivery, for shipments sent direct from the factory,
                  by transport mode (air, ocean, truck, air charter).
  2. Promises   - the chance a shipment arrives after its promised date, and by how many days,
                  for both routes: direct from the factory, or from a regional distribution centre (RDC).
  3. Freight    - freight cost per kg by route and mode, falling with shipment weight.
Experts' knowledge of typical lead times, freight rates and lateness goes in as priors (PRIOR below).
Each model is also refitted on shipments up to 2013 and checked against 2014-15 (backtest).

Run:  python analysis.py   (first run samples, ~15 min on 2 cores; later runs reuse results/cache/)
Out:  results/summary.json (key numbers), results/web.json (draws for the interactive page)
"""
import hashlib
import json
import pickle
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

ROOT = Path(__file__).parent
OUT = ROOT / "results"
CACHE = OUT / "cache"
RAW = ROOT / "data" / "SCMS_Delivery_History_Dataset.csv"
RAW_SHA256 = "918b992dd3e8d4b64d2a727b2c4ea607603d0c58f19484e73f7b78528c6a8673"
SEED = 2026
MODES = ["Air", "Ocean", "Truck", "Air Charter"]
ROUTES = ["Direct Drop", "From RDC"]
LANES = [(r, m) for r in ROUTES for m in MODES]
WEB_LANES = [("Direct Drop", "Air"), ("Direct Drop", "Ocean"), ("Direct Drop", "Truck"),
             ("From RDC", "Air"), ("From RDC", "Air Charter"), ("From RDC", "Truck")]
WEB_MODES = ["Air", "Ocean"]   # the intercontinental choice; direct truck is a regional lane (see README)
TEST_FROM = 2014          # backtest: fit on deliveries before this year, predict the rest
N_COUNTRIES = 12          # destinations shown on the page (the busiest)
# supplied largely from factories in the region, so its air and sea lanes are not comparable with the rest
NOT_ON_PAGE = ["South Africa"]
S_WEB = 1000              # posterior draws sent to the page

# --- Logistics experts' knowledge, written down as priors. Change these and re-run. ---
# (median, factor): the expert is 90% sure the value lies between median/factor and median*factor
PRIOR = dict(
    lead_days={"Air": (90, 2), "Ocean": (150, 2), "Truck": (45, 3), "Air Charter": (75, 2)},  # order to door, direct
    cost_usd_per_kg={"Air": (8, 2.5), "Ocean": (1.5, 3), "Truck": (2.5, 3), "Air Charter": (6, 3)},  # 1-tonne shipment
    scale_elasticity=(-0.3, 0.2),   # cost per kg falls ~0.3% for every 1% more weight (mean, sd)
    late_share=(0.10, 3),           # share of shipments arriving after the promised date
    late_days=(14, 3),              # when late: typically two weeks
)
lsd = lambda f: np.log(f) / 1.645


def load():
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == RAW_SHA256, "data file differs from the published one"
    d = pd.read_csv(RAW)
    date = lambda c, f: pd.to_datetime(d[c], format=f, errors="coerce")
    d["sched"], d["deliv"] = date("Scheduled Delivery Date", "%d-%b-%y"), date("Delivered to Client Date", "%d-%b-%y")
    d["po"] = date("PO Sent to Vendor Date", "%m/%d/%y")
    d["w"] = pd.to_numeric(d["Weight (Kilograms)"], errors="coerce")
    d["f"] = pd.to_numeric(d["Freight Cost (USD)"], errors="coerce")
    # one row per shipment (ASN/DN): line items of a shipment share its route, mode and dates
    s = d.groupby("ASN/DN #", sort=False).agg(
        country=("Country", "first"), route=("Fulfill Via", "first"), mode=("Shipment Mode", "first"),
        sched=("sched", "first"), deliv=("deliv", "first"), po=("po", "first"),
        w=("w", "sum"), f=("f", "sum"), value=("Line Item Value", "sum")).reset_index()
    s = s[s["mode"].isin(MODES)].copy()
    s["year"] = s.deliv.dt.year
    s["delay"] = (s.deliv - s.sched).dt.days
    s["lead"] = (s.deliv - s.po).dt.days
    s["cpk"] = s.f / s.w
    return s


def years(x, y0, y1):
    return np.clip(x.year.to_numpy() - y0, 0, y1 - y0)


def rw(name, n, scale, shape_prefix=()):
    """Centred random walk over years (mean zero), so other effects describe a typical year."""
    tau = pm.HalfNormal(f"tau_{name}", scale)
    z = pm.Normal(f"z_{name}", 0, 1, shape=(*shape_prefix, n - 1))
    w = pt.concatenate([pt.zeros((*shape_prefix, 1)), pt.cumsum(tau * z, axis=-1)], axis=-1)
    return pm.Deterministic(name, w - w.mean(axis=-1, keepdims=True)), tau


def pooled(name, shape, scale):
    sd = pm.HalfNormal(f"sd_{name}", scale)
    return pm.Deterministic(name, sd * pm.Normal(f"z_{name}", 0, 1, shape=shape)), sd


def sample(model, key):
    f = CACHE / f"{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    with model:
        idata = pm.sample(1000, tune=1000, chains=4, cores=2, target_accept=0.98, random_seed=SEED, progressbar=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(idata))
    return idata


def lead_model(x, C, Y):
    mu0 = np.log([PRIOR["lead_days"][m][0] for m in MODES])
    sd0 = lsd(np.array([PRIOR["lead_days"][m][1] for m in MODES]))
    ci, mi, yi = x.ci.to_numpy(), x.mi.to_numpy(), x.yi.to_numpy()
    with pm.Model() as m:
        a = pm.Normal("a", mu0, sd0)                      # typical country, typical year, per mode
        uc, _ = pooled("uc", C, 0.3)                      # destination country
        ucm, _ = pooled("ucm", (C, len(MODES)), 0.3)      # country x mode
        yr, _ = rw("yr", Y, 0.15)
        sig = pm.HalfNormal("sig", 0.5, shape=len(MODES))
        nu = pm.Gamma("nu", 2, 0.1)
        pm.StudentT("obs", nu=nu, mu=a[mi] + uc[ci] + ucm[ci, mi] + yr[yi], sigma=sig[mi], observed=np.log(x.lead))
    return m


def late_model(x, C, Y):
    lo = np.log(PRIOR["late_share"][0] / (1 - PRIOR["late_share"][0]))
    ci, li, ri, yi = x.ci.to_numpy(), x.li.to_numpy(), x.ri.to_numpy(), x.yi.to_numpy()
    late = (x.delay > 0).to_numpy()
    with pm.Model() as m:
        a = pm.Normal("a", lo, lsd(PRIOR["late_share"][1]) * 1.2, shape=len(LANES))
        uc, _ = pooled("uc", C, 0.5)
        yr, _ = rw("yr", Y, 0.3, (len(ROUTES),))           # each route has its own trend
        pm.Bernoulli("late", logit_p=a[li] + uc[ci] + yr[ri, yi], observed=late)
        dm = pm.Normal("dm", np.log(PRIOR["late_days"][0]), lsd(PRIOR["late_days"][1]), shape=len(LANES))
        ds = pm.HalfNormal("ds", 1.0, shape=len(LANES))
        pm.Normal("days", dm[li[late]], ds[li[late]], observed=np.log(x.delay.to_numpy()[late]))
    return m


def cost_model(x, C, Y):
    mu0 = np.log([PRIOR["cost_usd_per_kg"][m][0] for r, m in LANES])
    sd0 = lsd(np.array([PRIOR["cost_usd_per_kg"][m][1] for r, m in LANES]))
    ci, li, mi, yi = x.ci.to_numpy(), x.li.to_numpy(), x.mi.to_numpy(), x.yi.to_numpy()
    lw = np.log(x.w.to_numpy() / 1000)
    with pm.Model() as m:
        a = pm.Normal("a", mu0, sd0)                      # USD/kg for 1 tonne, per route x mode
        b = pm.Normal("b", *PRIOR["scale_elasticity"], shape=len(MODES))
        uc, _ = pooled("uc", C, 0.3)
        ucm, _ = pooled("ucm", (C, len(MODES)), 0.3)
        yr, _ = rw("yr", Y, 0.1)
        sig = pm.HalfNormal("sig", 1.0, shape=len(LANES))
        nu = pm.Gamma("nu", 2, 0.1)
        pm.StudentT("obs", nu=nu, mu=a[li] + b[mi] * lw + uc[ci] + ucm[ci, mi] + yr[yi], sigma=sig[li], observed=np.log(x.cpk))
    return m


def draws(idata, name, S=None):
    """posterior of `name`, samples on the first axis; thinned to S evenly spaced draws."""
    v = idata.posterior[name].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
    return v if S is None else v[np.linspace(0, len(v) - 1, S).astype(int)]


def next_year(idata, S, rng, steps=1, extra_dims=()):
    """year effect for `steps` years after the last one in the fit: random walk carried forward."""
    yr, tau = draws(idata, "yr", S), draws(idata, "tau_yr", S)
    tau = tau.reshape(-1, *[1] * (yr.ndim - 2))
    return yr[..., -1] + tau * np.sqrt(steps) * rng.standard_normal(yr[..., -1].shape)


def country_effect(idata, name, S, idx, rng):
    """country effect per draw; a destination unseen in the fit gets a fresh draw from the pooled spread."""
    u, sd = draws(idata, name, S), draws(idata, f"sd_{name}", S)
    out = []
    for i in idx:
        out.append(u[:, i] if i >= 0 else sd * rng.standard_normal(len(sd)))
    return np.stack(out, axis=1)


def codes(x, countries, y0, y1):
    x = x.copy()
    x["ci"] = x.country.map({c: i for i, c in enumerate(countries)}).fillna(-1).astype(int)
    x["mi"] = x["mode"].map({m: i for i, m in enumerate(MODES)})
    x["ri"] = x.route.map({r: i for i, r in enumerate(ROUTES)})
    x["li"] = [LANES.index((r, m)) for r, m in zip(x.route, x["mode"])]
    x["yi"] = years(x, y0, y1)
    return x


def lead_data(s):
    return s[(s.route == "Direct Drop") & s.lead.between(1, 730)].dropna(subset=["lead"])


def cost_data(s):
    return s[(s.w >= 10) & (s.f > 0)]


def fit_all(s, tag, y1, keys=("lead", "late", "cost")):
    y0 = int(s.year.min())
    countries = sorted(s.country.unique())
    C, Y = len(countries), y1 - y0 + 1
    out = {}
    for key, fn, sub in [("lead", lead_model, lead_data), ("late", late_model, lambda d: d.dropna(subset=["delay"])),
                         ("cost", cost_model, cost_data)]:
        if key not in keys:
            continue
        x = codes(sub(s), countries, y0, y1)
        print(f"{tag} {key}: {len(x)} shipments", flush=True)
        out[key] = sample(fn(x, C, Y), f"{tag}_{key}")
    return out, countries, y0


def diag(idata):
    r = az.rhat(idata)
    return dict(max_rhat=round(float(max(r[n].max() for n in r.data_vars)), 3), divergences=int(idata.sample_stats.diverging.sum()))


def qs(a, axis=0):
    return np.quantile(a, [0.05, 0.5, 0.95], axis=axis)


def backtest(s, rng):
    train = s[s.year < TEST_FROM]
    fits, countries, y0 = fit_all(train, "backtest", TEST_FROM - 1, keys=("lead", "late"))
    S = 4000
    cmap = {c: i for i, c in enumerate(countries)}
    # lead time: every 2014-15 shipment's predictive range
    t = lead_data(s[s.year >= TEST_FROM]).copy()
    L = fits["lead"]
    a, sig, nu = draws(L, "a"), draws(L, "sig"), draws(L, "nu")
    ci = [cmap.get(c, -1) for c in t.country]
    uc = country_effect(L, "uc", None, ci, rng)
    ucm_all, sd_cm = draws(L, "ucm"), draws(L, "sd_ucm")
    mi = t["mode"].map({m: i for i, m in enumerate(MODES)}).to_numpy()
    rows = []
    for k, (c, m, yr_) in enumerate(zip(ci, mi, t.year)):
        ucm = ucm_all[:, c, m] if c >= 0 else sd_cm * rng.standard_normal(S)
        yr = next_year(L, None, rng, steps=yr_ - (TEST_FROM - 1))
        sim = np.exp(a[:, m] + uc[:, k] + ucm + yr + sig[:, m] * rng.standard_t(nu))
        rows.append(qs(sim))
    q = np.array(rows)
    t["lo"], t["mid"], t["hi"] = q[:, 0], q[:, 1], q[:, 2]
    t["inside"] = (t.lead >= t.lo) & (t.lead <= t.hi)
    # lateness: predicted vs observed late shipments in 2014-15, per route
    tl = s[(s.year >= TEST_FROM)].dropna(subset=["delay"])
    La = fits["late"]
    a2, yr2, tau2 = draws(La, "a"), draws(La, "yr"), draws(La, "tau_yr")
    uc2 = country_effect(La, "uc", None, [cmap.get(c, -1) for c in tl.country], rng)
    late_bt = {}
    for ri, r in enumerate(ROUTES):
        sel = (tl.route == r).to_numpy()
        li = np.array([LANES.index((r, m)) for m in tl["mode"][sel]])
        # one shock per year, shared by every shipment delivered that year (random walk carried forward)
        steps = tl.year.to_numpy()[sel] - (TEST_FROM - 1)
        walk = np.cumsum(rng.standard_normal((S, steps.max())), axis=1) * tau2[:, None]
        yr = yr2[:, ri, -1][:, None] + walk[:, steps - 1]
        p = 1 / (1 + np.exp(-(a2[:, li] + uc2[:, sel] + yr)))
        n_late = (rng.random(p.shape) < p).sum(1)
        late_bt[r] = dict(n=int(sel.sum()), predicted=[int(v) for v in qs(n_late)], observed=int((tl.delay[sel] > 0).sum()))
    return t, late_bt


def main():
    rng = np.random.default_rng(SEED)
    s = load()
    y1 = int(s.year.max())
    fits, countries, y0 = fit_all(s, "full", y1)
    t, late_bt = backtest(s, rng)

    top = [c for c in s.country.value_counts().index if c not in NOT_ON_PAGE][:N_COUNTRIES]
    cidx = [countries.index(c) for c in top]
    S = S_WEB
    L, La, Co = fits["lead"], fits["late"], fits["cost"]

    # 1. lead time, direct from factory: predictive days for the next order, per country x mode
    a, sig, nu = draws(L, "a", S), draws(L, "sig", S), draws(L, "nu", S)
    uc, ucm, yrn = draws(L, "uc", S), draws(L, "ucm", S), next_year(L, S, rng)
    lead = {}
    for c, i in zip(top, cidx):
        lead[c] = {}
        for m in WEB_MODES:
            k = MODES.index(m)
            sim = np.exp(a[:, k] + uc[:, i] + ucm[:, i, k] + yrn + sig[:, k] * rng.standard_t(nu))
            lead[c][m] = np.clip(np.round(sim), 1, 999).astype(int).tolist()
    ld = lead_data(s)
    lead_obs = {c: {m: ld[(ld.country == c) & (ld["mode"] == m) & (ld.year >= y1 - 4)].lead.astype(int).tolist() for m in WEB_MODES} for c in top}

    # 2. promises: chance of arriving late, per country x route x mode, and how late (per lane)
    a2, uc2, yr2, tau2 = draws(La, "a", S), draws(La, "uc", S), draws(La, "yr", S), draws(La, "tau_yr", S)
    yrn2 = yr2[:, :, -1] + tau2[:, None] * rng.standard_normal((S, len(ROUTES)))
    dm, ds = draws(La, "dm", S), draws(La, "ds", S)
    key = lambda r, m: ("direct" if r == "Direct Drop" else "rdc") + "_" + m.lower().replace(" ", "_")
    late = {c: {key(r, m): np.round(1 / (1 + np.exp(-(a2[:, LANES.index((r, m))] + uc2[:, i] + yrn2[:, ROUTES.index(r)]))), 4).tolist()
                for r, m in WEB_LANES} for c, i in zip(top, cidx)}
    late_days = {key(r, m): dict(m=np.round(dm[:, LANES.index((r, m))], 3).tolist(), s=np.round(ds[:, LANES.index((r, m))], 3).tolist())
                 for r, m in WEB_LANES}
    ok = s.dropna(subset=["delay"])
    late_obs = {c: {key(r, m): [int(((g := ok[(ok.country == c) & (ok.route == r) & (ok["mode"] == m) ]).delay > 0).sum()), len(g)]
                    for r, m in WEB_LANES} for c in top}

    # 3. freight: typical USD/kg for 1 tonne next year, per country x direct mode; elasticity per mode
    a3, b3, uc3, ucm3, yrn3 = draws(Co, "a", S), draws(Co, "b", S), draws(Co, "uc", S), draws(Co, "ucm", S), next_year(Co, S, rng)
    cost = {c: {m: np.round(a3[:, LANES.index(("Direct Drop", m))] + uc3[:, i] + ucm3[:, i, MODES.index(m)] + yrn3, 4).tolist()
                for m in WEB_MODES} for c, i in zip(top, cidx)}
    elast = {m: np.round(b3[:, MODES.index(m)], 4).tolist() for m in WEB_MODES}

    # what the model learned vs the experts (typical country, typical year)
    af = draws(L, "a")
    acf = draws(Co, "a")
    learned = dict(
        lead={m: dict(prior=PRIOR["lead_days"][m], post=[round(float(v)) for v in qs(np.exp(af[:, k]))]) for k, m in enumerate(MODES)},
        cost={m: dict(prior=PRIOR["cost_usd_per_kg"][m], post=[round(float(v), 2) for v in qs(np.exp(acf[:, LANES.index(("Direct Drop", m))]))]) for m in MODES},
        elasticity=dict(prior=PRIOR["scale_elasticity"], post={m: [round(float(v), 2) for v in qs(draws(Co, "b")[:, k])] for k, m in enumerate(MODES)}),
        late={key(r, m): dict(post=[round(float(v), 3) for v in qs(1 / (1 + np.exp(-draws(La, "a")[:, LANES.index((r, m))])))],
                              days=[round(float(v), 1) for v in qs(np.exp(draws(La, "dm")[:, LANES.index((r, m))]))]) for r, m in WEB_LANES},
        late_prior=PRIOR["late_share"], late_days_prior=PRIOR["late_days"])

    # "expert meets data" demo: ocean shipments direct from the factory, in delivery order: >14 days late?
    oc = s[(s.route == "Direct Drop") & (s["mode"] == "Ocean")].dropna(subset=["delay"]).sort_values("deliv")
    demo = dict(date=oc.deliv.dt.strftime("%Y-%m").tolist(), late14=(oc.delay > 14).astype(int).tolist())

    hist = s.groupby(["year", "route", "mode"]).size().reset_index(name="n")
    bt = t.groupby("mode").inside.agg(["mean", "size"])
    W = dict(
        countries=top, modes=WEB_MODES, lanes=[dict(key=key(r, m), route=r, mode=m) for r, m in WEB_LANES],
        lead=lead, lead_obs=lead_obs, late=late, late_days=late_days, late_obs=late_obs,
        cost=cost, elasticity=elast, learned=learned, demo=demo,
        hist=dict(year=hist.year.tolist(), route=hist.route.tolist(), mode=hist["mode"].tolist(), n=hist.n.tolist()),
        backtest=dict(
            lead=dict(country=t.country.tolist(), mode=t["mode"].tolist(), date=t.deliv.dt.strftime("%Y-%m-%d").tolist(),
                      obs=t.lead.astype(int).tolist(), lo=t.lo.round().astype(int).tolist(), mid=t.mid.round().astype(int).tolist(),
                      hi=t.hi.round().astype(int).tolist()),
            lead_coverage={m: [round(float(r["mean"]), 3), int(r["size"])] for m, r in bt.iterrows()},
            late=late_bt),
        data=dict(shipments=len(s), lines=int(pd.read_csv(RAW, usecols=["ID"]).shape[0]), countries=len(countries),
                  first=str(s.deliv.min().date()), last=str(s.deliv.max().date()), year_last=y1,
                  n_lead=len(ld), n_cost=len(cost_data(s)), n_late=len(ok)),
        diagnostics={k: diag(v) for k, v in fits.items()},
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "web.json").write_text(json.dumps(W, separators=(",", ":"), ensure_ascii=False))
    summary = dict(data=W["data"], learned=learned, diagnostics=W["diagnostics"],
                   backtest=dict(lead_coverage=W["backtest"]["lead_coverage"], lead_coverage_all=round(float(t.inside.mean()), 3),
                                 n_lead=len(t), late=late_bt))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
