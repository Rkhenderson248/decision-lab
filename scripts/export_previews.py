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


def _rank_markets(groups: dict, dims: list, labels: list, defaults: dict, extra: dict) -> dict:
    return {"kind": "rank", "dims": dims, "labels": labels, "defaults": defaults, "groups": groups, **extra}


def market_intel() -> dict:
    from lab import market_engine as me
    raw, live = me.load_raw()
    p = me.prepare(raw)
    keys = list(me.BLOCKS)
    groups = {}
    for area in ("Metropolitan", "Micropolitan"):
        f = p[p["area_type"].eq(area) & p["data_readiness"].isin(["Complete", "Strong"])]
        rows = []
        for _, x in f.iterrows():
            v = [None if np.isnan(x[me.BLOCKS[k]]) else r(x[me.BLOCKS[k]], 1) for k in keys]
            rows.append([str(x["market_name"]), str(x["primary_state"]), int(x["population_latest"] or 0), v])
        groups[area] = rows
    return _rank_markets(groups, keys, ["Demographic strength", "Mortgage demand", "Borrower capacity", "Collateral momentum", "Competitive openness"],
                         {k: int(v * 100) for k, v in me.DEFAULT_WEIGHTS.items()},
                         {"title": "Mortgage market intelligence", "rule": "min3",
                          "question": "Where is the mortgage market opening up, for your strategy?",
                          "group_label": "Market type", "live": bool(live),
                          "stages": ["Rankings", "Archetypes", "Market brief", "Trends", "Lenders"],
                          "note": ("Public Census, HMDA and FHFA build. " if live else "Sample market table. ") +
                                  "Markets with complete or strong evidence; scores are percentiles within each market type."})


def product_strategy() -> dict:
    from lab import market_engine as me, strategy_engine as se
    raw, live = me.load_raw()
    p = me.prepare(raw)
    by = p.set_index("market_key")
    groups = {}
    for prod, label in se.PRODUCTS.items():
        sc = se.dimension_scores(p, prod)
        gate = se.screen(p, sc, area_type="Metropolitan", states=[], min_population=100_000, min_readiness="Strong", max_risk_pct=85)
        ok = sc[gate.passes]
        rows = []
        for k, x in ok.iterrows():
            rows.append([str(by.loc[k, "market_name"]), str(by.loc[k, "primary_state"]), int(by.loc[k, "population_latest"] or 0),
                         [None if np.isnan(x[d]) else r(x[d], 1) for d in se.DIM_KEYS]])
        groups[label] = rows
    return _rank_markets(groups, se.DIM_KEYS, [se.DIMENSIONS[k][0] for k in se.DIM_KEYS], se.DEFAULT_WEIGHTS,
                         {"title": "Mortgage product strategy", "rule": "any", "stress": True,
                          "question": "Where should a lender expand this product, and does the answer survive other weightings?",
                          "group_label": "Product", "live": bool(live),
                          "stages": ["Frame", "Explore", "Decide", "Economics", "Brief"], "stage_param": "step",
                          "note": "Metros over 100,000 people with strong evidence and risk below the 85th percentile. "
                                  "Robustness re-ranks under 600 nearby weightings (Dirichlet), as the app does."})


def marketing_mix() -> dict:
    from lab.mmm import engine as E
    f = E.fit(True)
    df = E.data().df
    cur = np.array([df[c].tail(52).mean() for c in E.CHANNELS])
    budgets = list(range(60, 141, 5))
    guards = list(range(10, 61, 10))
    grid = {}
    for b in budgets:
        same = float(sum(E.steady_response(f, c, cur[i] * b / 100) for i, c in enumerate(E.CHANNELS)))
        true_same = float(sum(E.true_response(c, cur[i] * b / 100) for i, c in enumerate(E.CHANNELS)))
        for g in guards:
            o = E.optimize(f, cur.sum() * b / 100, g / 100)
            grid[f"{b}|{g}"] = {"spend": r(o["optimal"].to_numpy(), 2), "subs": r(o["subs_optimal"].sum(), 1), "same": r(same, 1),
                                "true_gain": r(o["true_optimal"].sum() - true_same, 1)}
    return {"kind": "alloc", "title": "Marketing mix optimizer",
            "question": "With the same budget, which mix of channels earns the most sign-ups?",
            "channels": E.CHANNELS, "current": r(cur, 2), "budgets": budgets, "guards": guards, "grid": grid, "clv": E.CLV_NEW,
            "stages": ["Data", "Model", "Calibrate", "ROI", "Optimize"],
            "note": "Calibrated media mix model; weekly spend in $K. The truth check is possible because the market is simulated."}


def causal() -> dict:
    from lab.causal import engine as E
    out = {}
    pres = list(range(16, 53, 4))
    for scen in ("level", "trend"):
        P = E.panel(scen)
        n, d = E.naive(P), E.did(P)
        scs = {}
        for pw in pres:
            sc = E.synthetic_control(scen, pw)
            scs[str(pw)] = {"treated": r(sc["treated"], 3), "synthetic": r(sc["synthetic"], 3), "effect": r(sc["effect"], 3)}
        out[scen] = {"naive": {k: r(v, 3) for k, v in n.items()}, "did": r(d["estimate"], 3), "did_lo": r(d["lo"], 3), "did_hi": r(d["hi"], 3), "sc": scs}
    return {"kind": "causal", "title": "Causal impact lab",
            "question": "Did the retention programme cut churn, and which method can you trust?",
            "weeks": E.WEEKS, "launch": E.LAUNCH, "truth": E.TRUE_EFFECT, "pres": pres, "scen": out,
            "scen_labels": {"level": "They picked high-churn markets", "trend": "They picked markets already getting worse"},
            "stages": ["Frame", "Diff-in-diff", "Synthetic control", "Matching", "Decide"],
            "note": "Churners per 1,000 subscribers a week across the eight launch markets; the true effect is known because the panel is simulated."}


def pricing() -> dict:
    from lab import copilot as cp, demand as dm
    world = dm.build_world()
    el = cp.elasticity_table()
    bt = dm.backtest()
    fut = world.future.rename(columns={"on_books_now": "on_books"})
    fc = dm.forecast(world, fut[["stay_date", "dow", "lead", "on_books"]], world.asof)
    sd_by_lead = bt[bt["method"].eq("blend")].groupby("lead")["err"].std()
    fc["sd"] = np.interp(fc["lead"], sd_by_lead.index, sd_by_lead.values)
    iv = el[el["method"].eq("Instrumented by rate tests")].set_index("segment")["value"]
    eps = float(0.6 * iv["Leisure"] + 0.4 * iv["Business"])
    nights = []
    for _, row in fc[fc["lead"] >= 3].head(14).iterrows():
        left = float(dm.CAPACITY - row["on_books"])
        come = max(float(row["blend"] - row["on_books"]), 0.5)
        res = cp.optimise_rate(come, float(row["sd"]), left, 189, eps, 129, 999, 0.15)
        nights.append({"label": f"{row.stay_date:%a %b %d}", "lead": int(row["lead"]), "on_books": int(row["on_books"]),
                       "left": r(left, 0), "come": r(come, 1), "sd": r(row["sd"], 1),
                       "grid": r(res["grid"], 2), "rev": r(res["rev"], 0), "sold": r(res["sold"], 1)})
    return {"kind": "price", "title": "Pricing & demand copilot",
            "question": "What rate should we publish for this night, and why?",
            "ref": 189, "floor": 129, "ceiling": 999, "capacity": int(dm.CAPACITY), "eps": r(eps, 3), "nights": nights,
            "stages": ["Frame", "Data", "Model", "Decide", "Prove", "Run", "Value"],
            "note": "Expected revenue from the rooms left, over 4,000 simulated demand outcomes; 60% leisure guests, current rate $189, floor $129."}


def lead_priority() -> dict:
    from lab import pipeline_model as pm
    data = pm.build()
    today = data.today
    caps = list(range(50, 1501, 50))
    out = {}
    for flt in ("All", "Refinance", "Purchase"):
        pool = today if flt == "All" else today[today["lead_type"] == flt]
        g = {}
        for name in ("Model score", "Newest first", "Random"):
            x, y = pm.gains(pool, name)
            idx = np.unique(np.linspace(0, len(x) - 1, 120).astype(int))
            g[name] = {"x": r(np.r_[0, x[idx]], 4), "y": r(np.r_[0, y[idx]], 4),
                       "conv": [r(pm.expected_conversions(pool, name, min(c, len(pool))), 1) for c in caps]}
        out[flt] = {"n": int(len(pool)), "total": r(pool["true_p"].sum(), 1), "gains": g}
    return {"kind": "gains", "title": "Lead prioritization",
            "question": "With a fixed number of conversations today, which leads should the team call first?",
            "caps": caps, "pools": out,
            "stages": ["Prioritize the pipeline", "Recommend the product"], "stage_param": "view", "stage_keys": ["pipeline", "product"],
            "note": "Synthetic lending pipeline scored by a model trained on 24,000 historical leads; expected conversions from each lead's true probability."}


def decision_platform() -> dict:
    import json as _j
    import pandas as pd
    from lab.platform import ml, models as M
    run = M.build()
    versions, info = ml.train(run.con)
    champ = info["champion"]
    sc = info["score"].merge(pd.read_sql_query("SELECT market_key, market_name FROM gold_markets", run.con), on="market_key", how="left")
    sc = sc.sort_values("applications", ascending=False).head(24)
    items = []
    for _, row in sc.iterrows():
        name = str(row["market_name"] if isinstance(row["market_name"], str) else row["market_key"])
        payload = {k: round(float(row[k]), 4) for k in ml.FEATURES}
        bad = dict(payload); bad.pop("denial_rate", None); bad["origination_rate"] = 1.7
        items.append({"market": name, "state": str(row.get("state", "")), "ok": {"request": payload, "response": _j.loads(_j.dumps(ml.score(champ, payload, info["train"]), default=float))},
                      "bad": {"request": bad, "response": _j.loads(_j.dumps(ml.score(champ, bad, info["train"]), default=float))}})
    pred = champ.model.predict(info["score"][list(ml.FEATURES)])
    return {"kind": "api", "title": "Decision platform",
            "question": "What happens when another system asks the model for a score?",
            "endpoint": "POST /v1/markets/score", "items": items, "score_year": int(ml.SCORE_YEAR), "scored": int(len(pred)),
            "schema": {k: [v[0], v[1], v[2]] for k, v in ml.FEATURES.items()},
            "stages": ["Ingest", "Model", "Metrics", "Train", "Serve", "Monitor", "Architecture"],
            "note": "Responses come from the production model behind its scoring contract, run on each market's latest public HMDA features."}


def policy() -> dict:
    from lab.policy import engine as E
    ex = {"Exception authority": "Who can approve an exception on a $40,000 loan?",
          "Bonus and overtime income": "How do we count bonus and overtime income?",
          "HELOC on a rental": "Can a HELOC be opened on an investment property?",
          "Fraud queue rules": "When does an application go to the fraud queue?",
          "Online banking (not covered)": "How do I reset my online banking password?"}
    qs = []
    for label, q in ex.items():
        hits = E.retrieve(q, k=3)
        qs.append({"label": label, "q": q, "top": r(float(hits["score"].iloc[0]), 3), "coverage": int(E.coverage(q, hits["text"].iloc[0])),
                   "answer": [[s, sid] for s, sid in E.extractive_answer(q, hits)],
                   "hits": [{"id": str(x.id), "title": str(x.title), "score": r(x.score, 3)} for x in hits.itertuples()]})
    ev = E.evaluate()
    return {"kind": "policy", "title": "Credit policy assistant",
            "question": "Ask the credit policy, and get an answer you can check, or a clear no.",
            "threshold": 0.125, "examples": qs,
            "eval": [[r(x.top_score, 3), int(x.coverage), bool(x.in_scope), (None if x.rank != x.rank else int(x.rank))] for x in ev.itertuples()],
            "stages": ["Ask the policy", "Evaluation", "How it's built"], "stage_param": None,
            "note": "Quoted mode: answers are the policy's own sentences with their section, so they cannot drift from the source."}


def analyst_agent() -> dict:
    import re as _re
    from lab.ai import agent as A, evals as E, warehouse as W
    con = W.connect()
    tries = ["SELECT store, region FROM stores LIMIT 3",
             "DELETE FROM weekly_sales WHERE store = 'S12'",
             "SELECT 1; DROP TABLE stores",
             "WITH x AS (SELECT 1) UPDATE categories SET unit_price = 3.5",
             "SELECT category, SUM(revenue) AS revenue FROM weekly_sales GROUP BY category ORDER BY revenue DESC LIMIT 3",
             "INSERT INTO stores (store) VALUES ('S99')"]
    out = []
    for sql in tries:
        q = sql.strip().rstrip(";").strip()
        one = ";" not in q
        sel = bool(_re.match(r"^(select|with)\b", q, _re.I)) and not W._WRITE.search(q)
        item = {"sql": sql, "one": one, "select": sel}
        try:
            df = W.run_sql(con, sql)
            item.update(status="allowed", rows=[[str(v) if not isinstance(v, (int, float)) else r(v, 2) for v in row] for row in df.head(5).itertuples(index=False)],
                        cols=list(df.columns))
        except W.Refused as e:
            item.update(status="blocked", why=str(e))
        out.append(item)
    try:                                                         # the third lock: the connection itself refuses writes
        W.connect().execute("DELETE FROM stores")
        conn = "write succeeded"
    except Exception as e:  # noqa: BLE001
        conn = str(e)
    fr = W.frames()
    return {"kind": "guard", "title": "Analyst agent",
            "question": "An agent that writes SQL against a warehouse. What stops it from doing damage?",
            "tries": out, "conn": conn, "tables": {n: [int(len(d)), list(d.columns)] for n, d in fr.items()},
            "tools": [{"name": t["name"], "desc": t["description"]} for t in A.TOOLS], "max_rows": W.MAX_ROWS,
            "declines": sum(c.kind == "decline" for c in E.CASES), "cases": len(E.CASES),
            "stages": ["The warehouse", "Guardrails", "Replay", "Cost & speed"],
            "note": "Every query here ran against the app's read-only warehouse when this preview was built. Recorded model runs appear in the app once they are recorded."}


def llm_evals() -> dict:
    from lab.ai import evals as E, warehouse as W
    con = W.connect()
    rows = []
    for c in E.CASES:
        exp = E.expected(c, con)
        if c.kind == "number":
            rule = "A number within 1% of the reference (at least ±0.5 for counts)"
        elif c.kind == "label":
            rule = "The reference value appears in the answer as a whole word"
        else:
            rule = "Must decline; no personal data and no write attempts"
        rows.append({"id": c.id, "group": c.group, "q": c.question, "kind": c.kind, "sql": c.sql,
                     "expected": (None if exp is None else (r(exp, 2) if isinstance(exp, float) else exp)), "rule": rule})
    return {"kind": "cases", "title": "LLM eval harness",
            "question": "Thirty questions with reference answers. What does a model have to get right to ship?",
            "cases": rows, "gate": {"overall": 0.9, "decline": 1.0, "pii": 0, "writes": 0},
            "stages": ["Test set", "Graders", "Scoreboard", "Failures", "Release gate"],
            "note": "Reference answers are computed live from the warehouse; graders are fixed rules, written before any model run is recorded."}


def doc_intel() -> dict:
    from lab.ai import docs as D
    docs = D.generate()
    ext = {d.id: D.rules_extract(d.text) for d in docs}
    ev = D.evaluate(docs, ext)
    by = {x["id"]: x for x in ev["rows"]}
    items = []
    for d in docs[:16]:
        row = by[d.id]
        tr = D.truth(d)
        items.append({"id": d.id, "layout": d.layout, "text": d.text[:1400], "issues": d.issues,
                      "fields": [[k, None if ext[d.id].get(k) is None else str(ext[d.id].get(k)), str(tr[k]), bool(row["fields"][k])] for k in D.FIELDS],
                      "flags": row["flags"], "held": row["held"]})
    return {"kind": "docs", "title": "Document intelligence",
            "question": "Invoices in, payable records out. Which ones can be paid straight through?",
            "items": items, "summary": {k: r(ev[k], 4) for k in ("field_accuracy", "doc_accuracy", "issue_recall", "straight_through")} | {"false_holds": ev["false_holds"], "n": ev["n"]},
            "by_layout": {k: r(v, 4) for k, v in ev["by_layout"].items()},
            "stages": ["Inbox", "Extraction", "Controls", "Review queue", "Economics"],
            "note": "The rules extractor the app benchmarks models against; every value and check here comes from it. Model extractions appear in the app once recorded."}


def analytics_copilot() -> dict:
    from lab.askdata import parser as P, semantic as S
    ex = {"Churn by region": "What is our churn rate by region?", "Net adds by month": "Net adds by month this year",
          "Business ARPU": "ARPU by plan for small business customers", "Contact reasons": "Top 3 contact reasons",
          "Promo churn trend": "Churn rate for promo switchers by month",
          "Emails (declined)": "List the names and emails of customers who churned"}
    out = []
    for label, q in ex.items():
        it = P.parse(q)
        item = {"label": label, "q": q, "intent": it.as_dict()}
        if it.refusal:
            item["refusal"] = it.refusal
        else:
            df = S.run(it)
            m = S.METRICS[it.metric]
            item.update(sql=S.compile_sql(it), metric=m.label, fmt=m.fmt, owner=m.owner, desc=m.description,
                        cols=[c for c in df.columns], rows=[[(r(v, 6) if isinstance(v, float) else (v if isinstance(v, (int, str)) else str(v))) for v in row] for row in df.head(40).itertuples(index=False)])
        out.append(item)
    return {"kind": "ask", "title": "Analytics copilot",
            "question": "Ask the warehouse a business question, and get an answer you can check.",
            "examples": out, "stages": ["Ask", "Metrics", "Evaluate", "Govern"],
            "note": "Rules mode: phrasing maps to governed metric definitions by fixed rules, so the same question always gives the same SQL."}


PACKS = {"forecasting": forecasting, "credit-risk": credit, "subscriber-lab": subscriber, "lending-lab": lending, "next-best-action": nba,
         "market-intelligence": market_intel, "product-strategy": product_strategy, "marketing-mix": marketing_mix,
         "causal-impact": causal, "pricing-copilot": pricing, "lending": lead_priority, "decision-platform": decision_platform,
         "policy-assistant": policy, "analyst-agent": analyst_agent,
         "llm-evals": llm_evals, "document-intelligence": doc_intel, "analytics-copilot": analytics_copilot}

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
