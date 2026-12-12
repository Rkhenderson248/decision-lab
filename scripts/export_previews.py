"""Export small preview packs for richardhenderson.io.

The website shows an interactive preview of each lab without loading the app. Every number in a pack comes from
the same deterministic code the app runs (same seeds, same models); nothing is invented or hand-edited. The
website renders the packs with its own charts and sends visitors to the app for everything else.

Run:  python scripts/export_previews.py [out_dir]      (default: previews/)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")


def r(x, d=4):
    """Round floats (and arrays of them) for a compact, stable file."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, d) for v in x]
    return round(float(x), d)


def forecasting() -> dict:
    from lab.forecast import data as D, models as M
    study = M.run()
    last = study.folds[-1]
    o, Y = last["o"], study.chain.wide.values.astype(float)
    dates = D.week_dates()
    hist = 39                                                     # three quarters of history before the forecast
    cov = study.coverage[0.8]
    scores = study.scores.groupby("model")["WAPE"].mean()
    series = []
    for j, c in enumerate(study.columns):
        s, cat = c.split("|")
        series.append({
            "store": s, "cat": cat,
            "hist": r(Y[o + 1 - hist:o + 1, j], 1),
            "actual": r(last["y"][:, j], 1),
            "sn": r(last["sn"][:, j], 1), "ets": r(last["ets"][:, j], 1), "gbm": r(last["gbm"][:, j], 1),
            "lo": r(cov["L"][:, j], 1), "hi": r(cov["U"][:, j], 1),
        })
    return {
        "kind": "forecast",
        "title": "Forecasting at scale",
        "question": "How much of each category will each store sell next quarter, and how sure are we?",
        "weeks": [str(d.date()) for d in dates[o + 1 - hist:o + 1 + M.H]],
        "hist": hist, "h": M.H,
        "models": {"sn": "Seasonal naive", "ets": "Holt-Winters (damped)", "gbm": "Global gradient boosting"},
        "wape": {"sn": r(scores["Seasonal naive"]), "ets": r(scores["Holt-Winters (damped)"]), "gbm": r(scores["Global gradient boosting"])},
        "coverage80": r(cov["coverage"]),
        "stores": sorted({x["store"] for x in series}), "cats": D.CATEGORIES,
        "regions": D.REGIONS,
        "series": series,
        "stages": ["Demand", "Model bake-off", "Reconcile", "Uncertainty", "Order", "Monitor"],
        "note": "Last backtest quarter, 13 weeks ahead. The band is the 80% conformal interval for the boosted model.",
    }


def credit() -> dict:
    from sklearn.metrics import roc_curve
    from lab.credit import data as D, loss as X, models as M
    book = D.simulate()
    champ, bench, (dev, oot, bk) = M.train(book.loans)
    lgd = X.fit_lgd(book.loans)
    curve = X.marginal_curve(book.loans, book.perf)
    beta_u, _ = X.macro_beta(book.loans, book.perf)
    act = M.frame(book.loans[book.loans.end_state == "Active"])
    p_act = champ.model.predict_proba(act[M.COLS])[:, 1]
    lgd_act = lgd.predict(act)
    shocks = [round(s, 1) for s in np.arange(0, 6.01, 0.5)]
    mults = [0.8, 1.0, 1.2]
    grid = {str(m): [r(X.ecl(act, p_act, lgd_act, curve, beta_u, shock=s, lgd_mult=m)["ecl"].sum(), 0) for s in shocks] for m in mults}
    y = oot["default_12m"].values
    roc = {}
    for key, fit in (("champ", champ), ("bench", bench)):
        fpr, tpr, _ = roc_curve(y, fit.p_oot)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
        roc[key] = {"fpr": r(fpr[idx]), "tpr": r(tpr[idx]), "auc": r(fit.auc_oot)}
    ead = float(X.ecl(act, p_act, lgd_act, curve, beta_u)["ead_now"].sum()) if "ead_now" in X.ecl(act, p_act, lgd_act, curve, beta_u) else None
    return {
        "kind": "stress",
        "title": "Credit risk & loss lab",
        "question": "How much will this book lose over its life, and how much does a recession add?",
        "shocks": shocks, "mults": [str(m) for m in mults], "reserve": grid,
        "scenarios": X.SCENARIOS, "weights": X.WEIGHTS,
        "loans": int(len(act)), "ead": r(ead, 0) if ead else None,
        "roc": roc, "names": {"champ": champ.name, "bench": bench.name},
        "stages": ["Portfolio", "PD model", "Loss & reserve", "Scenarios", "Backtest", "Audit defense", "Ownership"],
        "note": "Lifetime expected credit loss on the open book at the cutoff; out-of-time ROC on 2024 originations.",
    }


def subscriber() -> dict:
    from lab.sub import data as D, models as M
    base = M.base_today()
    pool = base.copy()
    pool["value_uplift"] = pool["uplift"] * pool["clv"] - D.OFFER_COST
    budgets = list(range(1000, 15001, 500))
    ranks = {"value": "value_uplift", "uplift": "uplift", "risk": "churn_6m"}
    out = {}
    for k, col in ranks.items():
        srt = pool.sort_values(col, ascending=False)
        cu, cv = np.cumsum(srt["uplift"].to_numpy()), np.cumsum((srt["uplift"] * srt["clv"]).to_numpy())
        out[k] = {"saved": [r(cu[b - 1], 1) for b in budgets], "net": [r(cv[b - 1] - D.OFFER_COST * b, 0) for b in budgets]}
    up = M.uplift()
    cp = up.test
    n_c = len(cp)
    qini = {}
    for col in ("uplift", "risk"):
        q = M.qini(cp, col)
        qini[col] = {"x": r(q["share"].to_numpy() * n_c, 0), "y": r(q["saved"].to_numpy(), 1)}
    seg = (pool.groupby("segment")["uplift"].mean() * 100).sort_values(ascending=False)
    return {
        "kind": "budget",
        "title": "Subscriber value lab",
        "question": "With a fixed number of retention offers, who should get one?",
        "budgets": budgets, "ranks": {"value": "Value saved (uplift × lifetime value)", "uplift": "Uplift (churners saved)", "risk": "Churn risk (the usual approach)"},
        "outcomes": out, "offer_cost": D.OFFER_COST, "active": int(len(pool)),
        "better_alone": int((pool["uplift"] < -0.01).sum()),
        "qini": qini, "campaign": int(n_c),
        "segments": {"name": list(seg.index), "pts": r(seg.to_numpy(), 2)},
        "stages": ["Trends", "Value", "Segment", "Churn", "Treat", "Price", "Test", "Care", "Govern"],
        "note": "Expected churners saved and net value from last quarter's randomised campaign, scored on today's base.",
    }


def lending() -> dict:
    from lab.cu import models as M
    U = M.underwriting()
    grids = {}
    for lgd in (0.4, 0.6, 0.8):
        ct = M.cutoff_table(U.test, lgd=lgd)
        grids[str(lgd)] = r(ct["profit"].to_numpy(), 0)
    ct = M.cutoff_table(U.test)
    return {
        "kind": "cutoff",
        "title": "Lending decision lab",
        "question": "Where should the approval cut-off sit, and what does each point of score cost?",
        "cutoff": [int(c) for c in ct["cutoff"]],
        "approval": r(ct["approval_rate"].to_numpy()), "bad": r(ct["bad_rate"].to_numpy()), "approved": [int(v) for v in ct["approved"]],
        "air": r(ct["air"].to_numpy(), 3), "profit": grids, "lgds": ["0.4", "0.6", "0.8"], "nim": 0.045,
        "test_n": int(len(U.test)),
        "stages": ["Know", "Acquire", "Underwrite", "Fraud", "Price", "Cross-sell", "Retain", "Collect", "Govern"],
        "note": "Scorecard on held-out applications; one-year view per loan at a 4.5% net margin.",
    }


def nba() -> dict:
    from lab.nba import data as D, models as M
    S = M.run()
    n, v = len(S.v_hat), S.v_hat
    rules = S.policies["Current rules"].action
    pred = lambda act: float(v[np.arange(n), act].mean() * n)        # noqa: E731  model-predicted profit a month
    bundles = [0, 2500, 5000, 7500, 10000, 15000]
    caps = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1.0]
    grid = {}
    for b in bundles:
        for c in caps:
            act, sh = M.constrained(v, {"Gear bundle": b, "10% coupon": M.CAPACITY["10% coupon"]}, c)
            grid[f"{b}|{c}"] = {"mix": [int(x) for x in np.bincount(act, minlength=M.A)], "profit": r(pred(act), 0),
                                "bundle_price": r(sh["Gear bundle"], 2), "contact_price": r(sh["Contact slot"], 2)}
    dr = S.ope[S.ope.estimator == "Doubly robust"].set_index("policy")
    return {
        "kind": "mix",
        "title": "Next best action",
        "question": "Who gets which offer when bundles, coupons and attention are scarce?",
        "actions": D.ACTIONS, "customers": n, "bundles": bundles, "caps": caps,
        "defaults": {"bundles": M.CAPACITY["Gear bundle"], "cap": M.CONTACT_CAP, "coupons": M.CAPACITY["10% coupon"]},
        "grid": grid,
        "rules": {"mix": [int(x) for x in np.bincount(rules, minlength=M.A)], "profit": r(pred(rules), 0)},
        "nolimits": r(pred(v.argmax(1)), 0),
        "shipped_gain": [r(x * n, 0) for x in S.gain],
        "auc": r(S.auc),
        "stages": ["The log", "Response model", "Choose within limits", "Judge before launch", "Guardrails", "Roll out"],
        "note": "Profit is the response model's prediction for 60,000 customers in a month; the shipped policy's +$195K is "
                "the doubly robust estimate on held-out customers, with guardrails.",
    }


PACKS = {"forecasting": forecasting, "credit-risk": credit, "subscriber-lab": subscriber, "lending-lab": lending, "next-best-action": nba}

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "previews")
    only = sys.argv[2:]                                           # optional: export only these packs
    out.mkdir(parents=True, exist_ok=True)
    for key, fn in PACKS.items():
        if only and key not in only:
            continue
        pack = fn()
        pack["app"] = key
        (out / f"{key}.json").write_text(json.dumps(pack, separators=(",", ":")))
        print(f"{key}: {(out / f'{key}.json').stat().st_size / 1024:.1f} KB")
