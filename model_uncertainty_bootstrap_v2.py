"""
model_uncertainty_bootstrap_v2.py

Updated with paper-aligned thresholds:
- Primary acceptance threshold: max|res| <= 9.95 mm^2 (Paper Q3)
- Secondary reporting threshold: <= 5.66 mm^2 (Paper Q2)
- TPA tolerance default: +-5.0% (accommodating the paper's -3.7% TPA shift)

Usage:
    python model_uncertainty_bootstrap_v2.py --n-boot 30 --n-seed 10 --tols 0.05
"""
import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import differential_evolution

from or_freecad_loop_4cav import (
    BOUNDS, EXCEL_PATH, FEATURE_COLS, evaluate_2d_exact,
)

PORTS = ["A1", "A2", "A3", "A4"]


def fit_cb(X, y, seed):
    m = CatBoostRegressor(
        iterations=400, learning_rate=0.05, depth=6,
        random_seed=seed, verbose=0, allow_writing_files=False
    )
    m.fit(X, y)
    return m


def solve(model, cfg, tpa_ref, tol, band_main=9.95, band_sub=5.66, opt_seed=42):
    """DE minimising the worst port residual, TPA kept within +-tol of tpa_ref."""
    lo, hi = tpa_ref * (1 - tol), tpa_ref * (1 + tol)

    def residuals(scales):
        m = evaluate_2d_exact(scales, cfg)
        X = np.array([[p[c] for c in FEATURE_COLS] for p in m["q1_ports"]])
        act = np.array([p["Area"] for p in m["q1_ports"]])
        return act, act - model.predict(X), m["total_port_area"]

    def obj(s):
        _, res, tpa = residuals(s)
        ex = max(0.0, lo - tpa, tpa - hi)
        return float(np.max(np.abs(res))) + 10.0 * ex ** 2

    r = differential_evolution(
        obj, BOUNDS, seed=opt_seed, maxiter=80,
        popsize=10, tol=1e-2, polish=False
    )
    act, res, tpa = residuals(r.x)
    abs_res = np.abs(res)
    max_res = float(np.max(abs_res))
    drift = 100.0 * (tpa - tpa_ref) / tpa_ref

    in_tpa = abs(drift) <= (tol * 100.0 + 0.05)
    ok_main = (max_res <= band_main) and in_tpa
    ok_sub = (max_res <= band_sub) and in_tpa
    ports_in_sub = int(np.sum(abs_res <= band_sub))

    return act, max_res, tpa, drift, bool(ok_main), bool(ok_sub), ports_in_sub


def summarize(df, label, band_main, band_sub):
    c = df[df.converged]
    n_tot = len(df)
    n_sub = int(df.converged_sub.sum())
    pct_ports_sub = 100.0 * df.ports_in_sub.sum() / (4 * n_tot)

    print(f"\n--- {label} ---")
    print(f"   Converged <= {band_main:.2f} mm² (Q3): {len(c)}/{n_tot} ({100*len(c)/n_tot:.1f}%)")
    print(f"   Converged <= {band_sub:.2f} mm² (Q2): {n_sub}/{n_tot} ({100*n_sub/n_tot:.1f}%) | Ports <= {band_sub:.2f}: {pct_ports_sub:.1f}%")

    if len(c) < 3:
        print("   too few converged runs for distribution stats")
        return

    print(f"   TPA range = [{c.tpa.min():.1f}, {c.tpa.max():.1f}] | Median max|res| = {c.max_abs_res.median():.2f} mm²")
    print("   Port | range mm2 | std mm2 | share mean % | share std (pp)")
    for p in PORTS:
        sh = 100.0 * c[p] / c[PORTS].sum(axis=1)
        print(f"   {p}   | {c[p].max()-c[p].min():8.1f} | {c[p].std():7.1f} | "
              f"{sh.mean():12.2f} | {sh.std():8.2f}")
    ranks = Counter(
        "".join(map(str, np.argsort(-r[PORTS].values.astype(float)) + 1))
        for _, r in c.iterrows()
    )
    top, n = ranks.most_common(1)[0]
    print(f"   Port ranking (largest first): most common {top} in {n}/{len(c)} models; all orders: {dict(ranks)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--n-seed", type=int, default=10)
    ap.add_argument("--tols", type=float, nargs="+", default=[0.05])
    ap.add_argument("--band-main", type=float, default=9.95)
    ap.add_argument("--band-sub", type=float, default=5.66)
    args = ap.parse_args()

    df = pd.read_excel(EXCEL_PATH)
    df.columns = [c.strip() for c in df.columns]
    X, y = df[FEATURE_COLS].values, df["Area"].values
    groups = df["Total Port Area"].round(2).astype(str).values
    dies = np.unique(groups)
    sizes = Counter(groups)
    print(f"Rows={len(df)}  dies found by TPA grouping={len(dies)}  "
          f"rows/die: min={min(sizes.values())} max={max(sizes.values())}")

    cfg = json.load(open("params_4cav.json", encoding="utf-8"))
    tpa_ref = evaluate_2d_exact([1.0] * 4, cfg)["total_port_area"]
    print(f"Reference TPA = {tpa_ref:.1f} mm2  (bridge_w in params = {cfg['bridge_w']})")
    print(f"Thresholds: main <= {args.band_main} mm2 (Q3) | secondary <= {args.band_sub} mm2 (Q2)")

    rows = []
    rng = np.random.default_rng(2026)
    boot_sets = []
    for _ in range(args.n_boot):
        pick = rng.choice(dies, size=len(dies), replace=True)
        boot_sets.append(np.concatenate([np.where(groups == d)[0] for d in pick]))

    for tol in args.tols:
        print(f"\n===== TPA tolerance +-{tol*100:.1f}% =====")
        for i in range(args.n_seed):
            m = fit_cb(X, y, seed=100 + i)
            act, mr, tpa, dr, ok, ok_sub, p_sub = solve(
                m, cfg, tpa_ref, tol, args.band_main, args.band_sub
            )
            rows.append(dict(
                tol=tol, experiment="seed", id=i + 1,
                **{p: round(a, 2) for p, a in zip(PORTS, act)},
                max_abs_res=round(mr, 2), tpa=round(tpa, 1),
                tpa_drift_pct=round(dr, 2), converged=ok,
                converged_sub=ok_sub, ports_in_sub=p_sub
            ))
        for i, idx in enumerate(boot_sets):
            m = fit_cb(X[idx], y[idx], seed=1000 + i)
            act, mr, tpa, dr, ok, ok_sub, p_sub = solve(
                m, cfg, tpa_ref, tol, args.band_main, args.band_sub
            )
            rows.append(dict(
                tol=tol, experiment="die_bootstrap", id=i + 1,
                **{p: round(a, 2) for p, a in zip(PORTS, act)},
                max_abs_res=round(mr, 2), tpa=round(tpa, 1),
                tpa_drift_pct=round(dr, 2), converged=ok,
                converged_sub=ok_sub, ports_in_sub=p_sub
            ))
            if (i + 1) % 10 == 0:
                print(f"  [progress] die_bootstrap {i+1}/{args.n_boot} done", flush=True)

        out = pd.DataFrame(rows)
        for exp in ("seed", "die_bootstrap"):
            summarize(
                out[(out.tol == tol) & (out.experiment == exp)],
                f"{exp} | TPA +-{tol*100:.1f}%", args.band_main, args.band_sub
            )

    pd.DataFrame(rows).to_csv("bootstrap_model_uncertainty_v2_q3.csv", index=False)
    print("\nSaved: bootstrap_model_uncertainty_v2_q3.csv")


if __name__ == "__main__":
    main()