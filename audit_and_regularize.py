import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from or_freecad_loop_4cav import (
    EXCEL_PATH, FEATURE_COLS, BAND_OPT_MM2, BAND_EVAL_MM2, TPA_TOL_PCT, BOUNDS,
    train_catboost, evaluate_2d_exact, evaluate_in_freecad
)
from kbe_rules import compute_stage_b_rules


def main():
    cb_model, _ = train_catboost(EXCEL_PATH)
    base_cfg = json.load(open("params_4cav.json", encoding="utf-8"))

    # ---------------------------------------------------------
    # 1. فحص 2D مقابل FreeCAD على 10 توليفات عشوائية
    # ---------------------------------------------------------
    rng = np.random.default_rng(123)
    area_diffs, dist_diffs = [], []
    for _ in range(10):
        sc = rng.uniform(0.90, 1.10, size=4).tolist()
        m_fc = evaluate_in_freecad(sc, base_cfg, export_step=False)
        m_2d = evaluate_2d_exact(sc, base_cfg)
        area_diffs.append(max(abs(a["Area"] - b["Area"]) for a, b in zip(m_fc["q1_ports"], m_2d["q1_ports"])))
        dist_diffs.append(max(abs(a["Distance"] - b["Distance"]) for a, b in zip(m_fc["q1_ports"], m_2d["q1_ports"])))

    print("1. 10-POINT 2D vs FreeCAD AUDIT")
    print(f"   Max Area diff across 10 random runs : {max(area_diffs):.5f} mm² (mean={np.mean(area_diffs):.5f})")
    print(f"   Max Dist diff across 10 random runs : {max(dist_diffs):.5f} mm  (mean={np.mean(dist_diffs):.5f})")

    # ---------------------------------------------------------
    # 2. تحليل multistart_20_runs.csv (بدون هدف ثانوي)
    # ---------------------------------------------------------
    df = pd.read_csv("multistart_20_runs.csv")
    conv = df[df["converged"] == True]
    fail = df[df["converged"] == False]

    print("\n2. AUDIT OF EXISTING multistart_20_runs.csv")
    print(f"   Failed runs ({len(fail)}/{len(df)}):")
    for _, row in fail.iterrows():
        print(f"     Run #{int(row['run']):2d} | x0={row['x0']} | TPA_drift={row['tpa_drift_pct']:+.2f}% | max|res|={row['max_abs_res']:.1f}")

    corr_p3_p4 = conv["A3"].corr(conv["A4"])
    corr_p1_p2 = conv["A1"].corr(conv["A2"])
    near_tpa_bound = (conv["tpa_drift_pct"].abs() >= 1.5).sum()
    print(f"   Correlation (converged): corr(P3, P4) = {corr_p3_p4:+.3f} | corr(P1, P2) = {corr_p1_p2:+.3f}")
    print(f"   TPA clustering near ±2% (|drift| >= 1.5%): {near_tpa_bound}/{len(conv)} converged runs")

    # ---------------------------------------------------------
    # 3. اختبار الهدف الثانوي: + w_reg * sum((scale - 1)^2)
    # ---------------------------------------------------------
    def get_residuals(metrics):
        ports = metrics["q1_ports"]
        X_cur = np.array([[p[col] for col in FEATURE_COLS] for p in ports])
        actual = np.array([p["Area"] for p in ports])
        return actual, actual - cb_model.predict(X_cur)

    tpa_init = evaluate_2d_exact([1.0, 1.0, 1.0, 1.0], base_cfg)["total_port_area"]
    tpa_lo, tpa_hi = tpa_init * (1.0 - TPA_TOL_PCT), tpa_init * (1.0 + TPA_TOL_PCT)

    rng2 = np.random.default_rng(42)
    starts = [[1.0, 1.0, 1.0, 1.0]] + [rng2.uniform(0.92, 1.08, size=4).tolist() for _ in range(19)]
    w_reg = 1.0  # صغير جداً مقارنة بعقوبة الخروج من التسامح، فيعمل فقط داخل المنطقة المقبولة

    reg_runs = []
    for idx, x0 in enumerate(starts, 1):
        def obj_reg(port_scales):
            m = evaluate_2d_exact(port_scales, base_cfg)
            _, res = get_residuals(m)
            excess_res = np.maximum(0.0, np.abs(res) - BAND_OPT_MM2)
            tpa = m["total_port_area"]
            tpa_ex = max(0.0, tpa_lo - tpa, tpa - tpa_hi)
            reg_term = w_reg * float(np.sum((np.array(port_scales) - 1.0) ** 2))
            return float(np.sum(excess_res ** 2)) + 10.0 * (tpa_ex ** 2) + reg_term

        res_opt = minimize(obj_reg, x0=x0, method="Powell", bounds=BOUNDS, options={"maxiter": 8, "ftol": 1e-4})
        m = evaluate_2d_exact(res_opt.x, base_cfg)
        act, r_vec = get_residuals(m)
        max_res = float(np.max(np.abs(r_vec)))
        drift = 100.0 * (m["total_port_area"] - tpa_init) / tpa_init
        ok = (max_res <= BAND_EVAL_MM2) and (abs(drift) <= TPA_TOL_PCT * 100.0 + 0.05)
        reg_runs.append({
            "run": idx, "A1": act[0], "A2": act[1], "A3": act[2], "A4": act[3],
            "max_abs_res": max_res, "tpa_drift_pct": drift, "converged": ok,
            "weld_r": round(base_cfg["r_out"] * max(res_opt.x) + 4.0, 1),
        })

    df_reg = pd.DataFrame(reg_runs)
    df_reg.to_csv("multistart_20_regularized.csv", index=False)
    conv_r = df_reg[df_reg["converged"]]

    print("\n3. UNREGULARIZED vs REGULARIZED (min sum((s-1)^2)) — CONVERGED RUNS ONLY")
    print(f"   Converged: {len(conv)}/20 (unreg) vs {len(conv_r)}/20 (reg)")
    print(f"   Median max|res|: {conv['max_abs_res'].median():.2f} mm² (unreg) vs {conv_r['max_abs_res'].median():.2f} mm² (reg)")
    print("   Port | Unreg Range (mm²) | Reg Range (mm²) | Unreg Std | Reg Std")
    for p in ["A1", "A2", "A3", "A4"]:
        r_u = conv[p].max() - conv[p].min()
        r_r = conv_r[p].max() - conv_r[p].min()
        print(f"   {p}   | {r_u:17.1f} | {r_r:15.1f} | {conv[p].std():9.1f} | {conv_r[p].std():7.1f}")
    print(f"   weld_r range across regularized runs: [{conv_r['weld_r'].min()}, {conv_r['weld_r'].max()}] mm")


if __name__ == "__main__":
    main()