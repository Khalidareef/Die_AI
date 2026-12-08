"""
Optimizer-vs-problem diagnostics for the 4-cavity port-balancing loop.

Question: is the scatter of the final port areas (ranges 18-57 mm2) caused by
(a) the optimizer (Powell with maxiter=8 stopping early on a step-shaped
    CatBoost surface), or
(b) the problem itself (a wide feasible region, because the model error
    is of the same size as the tolerance)?

Everything runs in 2D (no FreeCAD). Put this file next to
or_freecad_loop_4cav.py, kbe_rules.py, params_4cav.json and
"Porthole Design Data.xlsx", then run:

    python experiments_optimizer_vs_problem.py --seeds 10 --samples 50000

Outputs:
    optimizer_vs_problem_runs.csv   one row per run
    (summary tables are printed)
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from sklearn.linear_model import LinearRegression

import or_freecad_loop_4cav as L
from kbe_rules import compute_stage_b_rules

BAND_EVAL = L.BAND_EVAL_MM2
BAND_OPT = L.BAND_OPT_MM2
TPA_TOL = L.TPA_TOL_PCT
BOUNDS = L.BOUNDS
FEATURES = L.FEATURE_COLS


# ----------------------------------------------------------------- setup
def load_cfg():
    cfg = json.load(open("params_4cav.json", encoding="utf-8"))
    sb = compute_stage_b_rules(
        W=cfg["W"], H=cfg["H"], wall=cfg["wall"],
        profile_zones=cfg["profile_zones"], n_cavities=4,
        D_die=cfg["D"], r_out_max=cfg["r_out"],
    )
    cfg["bridge_w"] = sb["bridge_w_mm"]["value"]
    cfg["weld_d"] = sb["weld_d_mm"]["value"]
    cfg["weld_r"] = sb["weld_r_mm"]["value"]
    cfg["bearing"] = sb["bearing_avg_mm"]["value"]
    cfg["T_m"] = sb["T_m_mm"]["value"]
    cfg["T_c"] = sb["T_c_mm"]["value"]
    cfg["relief"] = sb["relief_steps_mm"]["value"][0]
    cfg["shrinkage"] = sb["shrinkage_factor"]["value"]
    return cfg


def fit_models():
    cb, _ = L.train_catboost(L.EXCEL_PATH)
    df = pd.read_excel(L.EXCEL_PATH)
    df.columns = [c.strip() for c in df.columns]
    lin = LinearRegression().fit(df[FEATURES].values, df["Area"].values)
    return {"CatBoost": cb, "Linear": lin}


def eval_one(scales, cfg, model):
    m = L.evaluate_2d_exact(scales, cfg)
    X = np.array([[p[c] for c in FEATURES] for p in m["q1_ports"]])
    act = np.array([p["Area"] for p in m["q1_ports"]])
    res = act - model.predict(X)
    return act, res, m["total_port_area"]


def eval_batch(S, cfg, model):
    """Vectorised over samples: one model.predict call for all of them."""
    Xs, acts, tpas = [], [], []
    for s in S:
        m = L.evaluate_2d_exact(s, cfg)
        Xs.append([[p[c] for c in FEATURES] for p in m["q1_ports"]])
        acts.append([p["Area"] for p in m["q1_ports"]])
        tpas.append(m["total_port_area"])
    Xs = np.array(Xs).reshape(-1, len(FEATURES))
    acts = np.array(acts)
    res = acts - model.predict(Xs).reshape(-1, 4)
    return acts, res, np.array(tpas)


# ------------------------------------------------------------ objectives
def make_objective(kind, cfg, model, tpa_lo, tpa_hi):
    def obj(s):
        _, res, tpa = eval_one(s, cfg, model)
        tpa_pen = 10.0 * max(0.0, tpa_lo - tpa, tpa - tpa_hi) ** 2
        if kind == "band":      # the loss used so far: flat (zero) inside the band
            return float(np.sum(np.maximum(0.0, np.abs(res) - BAND_OPT) ** 2)) + tpa_pen
        if kind == "minmax":    # no flat region: minimise the worst residual
            return float(np.max(np.abs(res))) + tpa_pen
        raise ValueError(kind)
    return obj


def run_opt(method, kind, cfg, model, tpa_ref, seed):
    tpa_lo, tpa_hi = tpa_ref * (1 - TPA_TOL), tpa_ref * (1 + TPA_TOL)
    obj = make_objective(kind, cfg, model, tpa_lo, tpa_hi)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.92, 1.08, 4)
    if method == "powell_short":     # as in the current loop
        r = minimize(obj, x0, method="Powell", bounds=BOUNDS,
                     options={"maxiter": 8, "ftol": 1e-2})
    elif method == "powell_long":    # does early stopping matter?
        r = minimize(obj, x0, method="Powell", bounds=BOUNDS,
                     options={"maxiter": 200, "ftol": 1e-8, "xtol": 1e-6})
    elif method == "de":
        r = differential_evolution(obj, BOUNDS, seed=seed, popsize=12,
                                   maxiter=80, tol=1e-8, polish=False)
    else:
        raise ValueError(method)
    act, res, tpa = eval_one(r.x, cfg, model)
    drift = 100.0 * (tpa - tpa_ref) / tpa_ref
    ok = (np.max(np.abs(res)) <= BAND_EVAL) and (abs(drift) <= TPA_TOL * 100 + 0.05)
    return {
        "scales": np.round(r.x, 4).tolist(),
        "A1": act[0], "A2": act[1], "A3": act[2], "A4": act[3],
        "max_abs_res": float(np.max(np.abs(res))),
        "tpa_drift_pct": drift, "converged": bool(ok),
    }


def summarize(df):
    rows = []
    for (model, method, kind), g in df.groupby(["model", "method", "objective"]):
        c = g[g.converged]
        row = {"model": model, "method": method, "objective": kind,
               "converged": f"{len(c)}/{len(g)}"}
        if len(c):
            for a in ("A1", "A2", "A3", "A4"):
                row[f"{a}_range"] = round(c[a].max() - c[a].min(), 1)
            row["median_max_res"] = round(c.max_abs_res.median(), 2)
            # distinct solutions: scales rounded to 2 decimals
            row["distinct_sols"] = len({tuple(np.round(s, 2)) for s in c.scales})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------- feasible-region probe
def probe_region(cfg, models, tpa_ref, n, seed=0):
    """Sample scales uniformly and measure the feasible set directly,
    independent of any optimizer."""
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in BOUNDS]); hi = np.array([b[1] for b in BOUNDS])
    S = rng.uniform(lo, hi, size=(n, 4))
    out = []
    for name, model in models.items():
        acts, res, tpa = eval_batch(S, cfg, model)
        drift = 100.0 * (tpa - tpa_ref) / tpa_ref
        feas = (np.max(np.abs(res), axis=1) <= BAND_EVAL) & (np.abs(drift) <= TPA_TOL * 100)
        row = {"model": name, "n": n, "n_feasible": int(feas.sum()), "feasible_pct": round(100 * feas.mean(), 3)}
        if feas.sum() >= 5:
            F = acts[feas]
            for i in range(4):
                row[f"A{i+1}_min..max"] = f"{F[:, i].min():.0f}..{F[:, i].max():.0f}"
                row[f"A{i+1}_p5..p95"] = f"{np.percentile(F[:, i], 5):.0f}..{np.percentile(F[:, i], 95):.0f}"
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--samples", type=int, default=50000)
    args = ap.parse_args()

    cfg = load_cfg()
    models = fit_models()
    tpa_ref = L.evaluate_2d_exact([1.0] * 4, cfg)["total_port_area"]
    print(f"Baseline TPA = {tpa_ref:.1f} mm2 (+-{TPA_TOL*100:.0f}%)")

    # 1) feasible-region probe (optimizer-free)
    print("\n== 1. Feasible region by random sampling (optimizer-free) ==")
    pr = probe_region(cfg, models, tpa_ref, args.samples)
    print(pr.to_string(index=False))

    # 2) optimizer x model x objective
    print("\n== 2. Optimizer / model / objective grid ==")
    runs = []
    for mname, model in models.items():
        for method in ("powell_short", "powell_long", "de"):
            for kind in ("band", "minmax"):
                for seed in range(args.seeds):
                    r = run_opt(method, kind, cfg, model, tpa_ref, seed)
                    r.update(model=mname, method=method, objective=kind, seed=seed)
                    runs.append(r)
                print(f"  done {mname:8s} {method:13s} {kind}")
    df = pd.DataFrame(runs)
    df.to_csv("optimizer_vs_problem_runs.csv", index=False)
    print()
    print(summarize(df).to_string(index=False))

    print("\nHow to read it:")
    print(" - powell_long / DE give much narrower ranges than powell_short  -> optimizer stopping early.")
    print(" - Linear gives few distinct solutions, CatBoost many            -> step-shaped surface of the trees.")
    print(" - All three stay wide, and probe shows a wide feasible set      -> the problem is under-determined")
    print("   at the model-error scale; report it as a region, not a point.")
    print(" - 'minmax' picks one canonical point per model (no flat region).")


if __name__ == "__main__":
    main()