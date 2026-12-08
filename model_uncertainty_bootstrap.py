import os
import json
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from catboost import CatBoostRegressor
from or_freecad_loop_4cav import (
    EXCEL_PATH, FEATURE_COLS, BAND_EVAL_MM2, TPA_TOL_PCT, BOUNDS,
    evaluate_2d_exact
)


def fit_cb(X, y, seed):
    model = CatBoostRegressor(
        iterations=400, learning_rate=0.05, depth=6,
        random_seed=seed, verbose=0, allow_writing_files=False
    )
    model.fit(X, y)
    return model


def solve_de_minmax(model, base_cfg, tpa_lo, tpa_hi, opt_seed=42):
    def get_res(metrics):
        ports = metrics["q1_ports"]
        X_cur = np.array([[p[col] for col in FEATURE_COLS] for p in ports])
        actual = np.array([p["Area"] for p in ports])
        return actual, actual - model.predict(X_cur)

    def obj(scales):
        m = evaluate_2d_exact(scales, base_cfg)
        _, res = get_res(m)
        tpa = m["total_port_area"]
        tpa_ex = max(0.0, tpa_lo - tpa, tpa - tpa_hi)
        return float(np.max(np.abs(res))) + 10.0 * (tpa_ex ** 2)

    res_opt = differential_evolution(
        obj, bounds=BOUNDS, seed=opt_seed,
        maxiter=80, popsize=10, tol=1e-2, polish=False
    )
    m = evaluate_2d_exact(res_opt.x, base_cfg)
    act, r_vec = get_res(m)
    max_res = float(np.max(np.abs(r_vec)))
    tpa = m["total_port_area"]
    tpa_init = (tpa_lo + tpa_hi) / 2.0
    drift = 100.0 * (tpa - tpa_init) / tpa_init
    conv = (max_res <= BAND_EVAL_MM2) and (abs(drift) <= TPA_TOL_PCT * 100.0 + 0.05)
    return act, max_res, tpa, drift, conv


def summarize(df_sub, label):
    conv = df_sub[df_sub["converged"]]
    print(f"\n--- {label} (Converged: {len(conv)}/{len(df_sub)}) ---")
    if len(conv) == 0:
        print("   No converged runs.")
        return
    print(f"   Median max|res| = {conv['max_abs_res'].median():.2f} mm² | TPA range = [{conv['tpa'].min():.1f}, {conv['tpa'].max():.1f}] mm²")
    print("   Port |   Min .. Max (Width)  |  p10 .. p90   |  Median |  Std")
    for p in ["A1", "A2", "A3", "A4"]:
        mn, mx = conv[p].min(), conv[p].max()
        p10, p90 = np.percentile(conv[p], [10, 90])
        med, sd = conv[p].median(), conv[p].std()
        print(f"   {p}   | {mn:5.1f} .. {mx:5.1f} ({mx-mn:5.1f}) | {p10:5.1f} .. {p90:5.1f} | {med:7.1f} | {sd:5.1f}")


def main():
    # ---------------------------------------------------------
    # 1. فحص نتائج Linear من الملف السابق إن وُجد
    # ---------------------------------------------------------
    if os.path.exists("optimizer_vs_problem_runs.csv"):
        d = pd.read_csv("optimizer_vs_problem_runs.csv")
        lin = d[d["model"] == "Linear"]
        print("== 1. Linear Model Failure Diagnostic (from optimizer_vs_problem_runs.csv) ==")
        print(lin.groupby(["method", "objective"])["max_abs_res"].describe()[["count", "min", "50%", "max"]])
    else:
        print("== 1. optimizer_vs_problem_runs.csv not found; skipping Linear diagnostic. ==")

    # ---------------------------------------------------------
    # 2. تجهيز الداتا والـ Baseline
    # ---------------------------------------------------------
    df = pd.read_excel(EXCEL_PATH)
    df.columns = [c.strip() for c in df.columns]
    X_all = df[FEATURE_COLS].values
    y_all = df["Area"].values
    groups = df["Total Port Area"].round(2).astype(str).values
    unique_dies = np.unique(groups)

    base_cfg = json.load(open("params_4cav.json", encoding="utf-8"))
    tpa_init = evaluate_2d_exact([1.0, 1.0, 1.0, 1.0], base_cfg)["total_port_area"]
    tpa_lo, tpa_hi = tpa_init * (1.0 - TPA_TOL_PCT), tpa_init * (1.0 + TPA_TOL_PCT)

    rows = []

    # ---------------------------------------------------------
    # 2A. 10 بذور تدريب مختلفة (نفس البيانات)
    # ---------------------------------------------------------
    print("\n== 2A. Running 10 CatBoost Seeds (same data, DE minmax) ==")
    for i in range(10):
        m_cb = fit_cb(X_all, y_all, seed=100 + i)
        act, max_res, tpa, drift, conv = solve_de_minmax(m_cb, base_cfg, tpa_lo, tpa_hi, opt_seed=42)
        rows.append({
            "experiment": "seed_10", "id": i + 1,
            "A1": round(act[0], 2), "A2": round(act[1], 2),
            "A3": round(act[2], 2), "A4": round(act[3], 2),
            "max_abs_res": round(max_res, 2), "tpa": round(tpa, 1),
            "tpa_drift_pct": round(drift, 2), "converged": conv
        })
        print(f"   Seed {i+1:2d}/10 | conv={str(conv):<5} | max|res|={max_res:5.2f} | areas={np.round(act, 1)}")

    # ---------------------------------------------------------
    # 2B. 10 عينات Die-Level Bootstrap (عدم اليقين الحقيقي للداتا)
    # ---------------------------------------------------------
    print("\n== 2B. Running 10 Die-Level Bootstrap Models (DE minmax) ==")
    rng = np.random.default_rng(2026)
    for i in range(10):
        sampled_dies = rng.choice(unique_dies, size=len(unique_dies), replace=True)
        idx_list = [np.where(groups == d_id)[0] for d_id in sampled_dies]
        boot_idx = np.concatenate(idx_list)
        m_cb = fit_cb(X_all[boot_idx], y_all[boot_idx], seed=42)
        act, max_res, tpa, drift, conv = solve_de_minmax(m_cb, base_cfg, tpa_lo, tpa_hi, opt_seed=42)
        rows.append({
            "experiment": "die_bootstrap_10", "id": i + 1,
            "A1": round(act[0], 2), "A2": round(act[1], 2),
            "A3": round(act[2], 2), "A4": round(act[3], 2),
            "max_abs_res": round(max_res, 2), "tpa": round(tpa, 1),
            "tpa_drift_pct": round(drift, 2), "converged": conv
        })
        print(f"   Boot {i+1:2d}/10 | conv={str(conv):<5} | max|res|={max_res:5.2f} | areas={np.round(act, 1)}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv("bootstrap_model_uncertainty.csv", index=False)

    summarize(df_out[df_out["experiment"] == "seed_10"], "10 CatBoost Seeds (Training Stochasticity)")
    summarize(df_out[df_out["experiment"] == "die_bootstrap_10"], "10 Die-Level Bootstraps (Epistemic Data Uncertainty)")
    print("\nSaved: bootstrap_model_uncertainty.csv")


if __name__ == "__main__":
    main()