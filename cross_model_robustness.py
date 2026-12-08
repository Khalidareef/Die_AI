"""
cross_model_robustness.py

Why: a design balanced under ONE CatBoost model always reaches ~0 residual
(the trees are piecewise constant, so exact roots exist). That number says
nothing about quality. The meaningful question is:

    "A design balanced under model i - how large are its residuals under the
     OTHER models j (retrained on other die-level bootstrap samples)?"

Parts
  1. Single-model designs: solve per model (DE, minmax, TPA +-tol), then
     evaluate each design under every other model (cross-model residual).
  2. Ensemble design: one design that minimises the worst-case / mean residual
     over a DESIGN set of models; judged on HELD-OUT models.
  3. Reference: the untouched initial design (all scales = 1).

Usage (next to or_freecad_loop_4cav.py, params_4cav.json, the Excel):
    python cross_model_robustness.py --n-models 30 --n-design 20 --tol 0.05
Outputs: cross_model_designs.csv  (scales + areas of every design)
"""
import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import differential_evolution

from or_freecad_loop_4cav import BOUNDS, EXCEL_PATH, FEATURE_COLS, evaluate_2d_exact

Q2, Q3, LOOSE = 5.66, 9.95, 25.0


def fit(X, y, seed):
    m = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6,
                          random_seed=seed, verbose=0, allow_writing_files=False)
    m.fit(X, y)
    return m


def design_features(scales, cfg):
    m = evaluate_2d_exact(scales, cfg)
    X = np.array([[p[c] for c in FEATURE_COLS] for p in m["q1_ports"]])
    act = np.array([p["Area"] for p in m["q1_ports"]])
    return X, act, m["total_port_area"]


def residuals(scales, cfg, models):
    """|res| matrix: (n_models, 4)."""
    X, act, _ = design_features(scales, cfg)
    return np.array([np.abs(act - m.predict(X)) for m in models])


def solve(models, cfg, tpa_ref, tol, mode, seed):
    lo, hi = tpa_ref * (1 - tol), tpa_ref * (1 + tol)

    def obj(s):
        X, act, tpa = design_features(s, cfg)
        R = np.array([np.abs(act - m.predict(X)) for m in models])      # (k, 4)
        worst = R.max(axis=1)                                            # per model
        base = worst.max() if mode == "worst" else worst.mean()
        ex = max(0.0, lo - tpa, tpa - hi)
        return float(base) + 10.0 * ex ** 2

    r = differential_evolution(obj, BOUNDS, seed=seed, maxiter=60, popsize=10,
                               tol=1e-3, polish=False)
    return r.x


def stats(v, label):
    v = np.asarray(v)
    print(f"  {label:34s} median={np.median(v):6.2f}  p90={np.percentile(v, 90):6.2f}  "
          f"max={v.max():6.2f} | <=5.66: {100*np.mean(v <= Q2):5.1f}%  "
          f"<=9.95: {100*np.mean(v <= Q3):5.1f}%  <=25: {100*np.mean(v <= LOOSE):5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-models", type=int, default=30)
    ap.add_argument("--n-design", type=int, default=20)
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()
    assert 0 < args.n_design < args.n_models

    df = pd.read_excel(EXCEL_PATH)
    df.columns = [c.strip() for c in df.columns]
    X, y = df[FEATURE_COLS].values, df["Area"].values
    groups = df["Total Port Area"].round(2).astype(str).values
    dies = np.unique(groups)
    print(f"Rows={len(df)}  dies by TPA grouping={len(dies)}  rows/die {min(Counter(groups).values())}..{max(Counter(groups).values())}")

    cfg = json.load(open("params_4cav.json", encoding="utf-8"))
    tpa_ref = evaluate_2d_exact([1.0] * 4, cfg)["total_port_area"]
    print(f"Reference TPA={tpa_ref:.1f}  bridge_w={cfg['bridge_w']}  TPA tol=+-{args.tol*100:.1f}%")

    rng = np.random.default_rng(2026)
    models = []
    for i in range(args.n_models):
        pick = rng.choice(dies, size=len(dies), replace=True)
        idx = np.concatenate([np.where(groups == d)[0] for d in pick])
        models.append(fit(X[idx], y[idx], seed=1000 + i))
    design_m, test_m = models[:args.n_design], models[args.n_design:]
    print(f"{len(design_m)} design models, {len(test_m)} held-out models")

    rows = []

    # ---- 3. reference: initial design ------------------------------------
    print("\n== Reference: initial design (all scales = 1), per-model worst residual ==")
    ref = residuals([1.0] * 4, cfg, models).max(axis=1)
    stats(ref, "initial design, all models")

    # ---- 1. single-model designs, cross-evaluated -------------------------
    print("\n== 1. Single-model designs (each balanced under ONE design model) ==")
    own, cross_test = [], []
    for k, m in enumerate(design_m):
        s = solve([m], cfg, tpa_ref, args.tol, "worst", seed=k)
        R = residuals(s, cfg, models)                       # all models
        worst = R.max(axis=1)
        own.append(worst[k])
        cross_test.extend(worst[args.n_design:])            # held-out models only
        _, act, tpa = design_features(s, cfg)
        rows.append(dict(kind="single", id=k, scales=np.round(s, 4).tolist(),
                         **{f"A{i+1}": round(a, 2) for i, a in enumerate(act)}, tpa=round(tpa, 1)))
    stats(own, "own model (should be ~0)")
    stats(cross_test, "held-out models (the honest number)")

    # ---- 2. ensemble designs ---------------------------------------------
    print("\n== 2. Ensemble designs (balanced over all design models) ==")
    for mode in ("mean", "worst"):
        s = solve(design_m, cfg, tpa_ref, args.tol, mode, seed=7)
        worst_test = residuals(s, cfg, test_m).max(axis=1)
        worst_dsg = residuals(s, cfg, design_m).max(axis=1)
        _, act, tpa = design_features(s, cfg)
        rows.append(dict(kind=f"ensemble_{mode}", id=0, scales=np.round(s, 4).tolist(),
                         **{f"A{i+1}": round(a, 2) for i, a in enumerate(act)}, tpa=round(tpa, 1)))
        stats(worst_dsg, f"ensemble-{mode}: on design models")
        stats(worst_test, f"ensemble-{mode}: on HELD-OUT models")
        print(f"      areas={np.round(act, 1)}  shares%={np.round(100*act/act.sum(), 2)}  TPA={tpa:.0f}")

    pd.DataFrame(rows).to_csv("cross_model_designs.csv", index=False)
    print("\nSaved: cross_model_designs.csv")
    print("Reading guide: compare 'held-out' rows. If ensemble designs beat single-model designs there,")
    print("robust design is worth the extra cost; if both stay near the initial design's level,")
    print("the surrogate cannot separate designs at that tolerance.")


if __name__ == "__main__":
    main()