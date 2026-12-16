import json
import math
import subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from catboost import CatBoostRegressor
from kbe_rules import compute_stage_b_rules

FREECAD_PY = r"C:\Users\abm11\Downloads\FreeCAD_1.1.4-Windows-x86_64-py311\FreeCAD_1.1.4-Windows-x86_64-py311\bin\python.exe"
EXCEL_PATH = "Porthole Design Data.xlsx"
FEATURE_COLS = ["Distance", "Profile Area", "Profile Perim", "Total Port Area", "Dist Port Profile"]

BAND_OPT_MM2 = 20.0     # حد التحسين (هامش أمان قبل 25)
BAND_EVAL_MM2 = 25.0    # حد التقييم القياسي
TPA_TOL_PCT = 0.02      # قيد ±2% على المساحة الكلية
N_STARTS = 20
BOUNDS = [(0.90, 1.10)] * 4


def train_catboost(excel_path):
    df = pd.read_excel(excel_path)
    df.columns = [c.strip() for c in df.columns]
    X = df[FEATURE_COLS].values
    y = df["Area"].values

    domain = {
        col: (float(df[col].min()), float(df[col].max()))
        for col in FEATURE_COLS
    }

    model = CatBoostRegressor(
        iterations=400, learning_rate=0.05, depth=6,
        random_seed=42, verbose=0, allow_writing_files=False,
    )
    model.fit(X, y)
    return model, domain


def evaluate_2d_exact(port_scales, cfg):
    """
    حساب تحليلي دقيق في 2D لمساحة ومركز ثقل كل منفذ في الربع الأول
    (مطابق لهندسة make_porthole_4cav في fc_worker_4cav.py).
    """
    cx, cy = cfg["cx"], cfg["cy"]
    r_in, r_out, D = cfg["r_in"], cfg["r_out"], cfg["D"]
    w = cfg["bridge_w"] / 2.0
    sector_angles = [0, 90, 180, 270]
    q1_metrics = []

    for angle, scale, zone in zip(sector_angles, port_scales, cfg["profile_zones"]):
        r_cap = min(cx, cy) - 3.0 if angle in (180, 270) else (D / 2.0) - math.hypot(cx, cy) + 25.0
        r_out_i = max(min(r_out * float(scale), r_cap), r_in + 4.0)
        r_min = max(r_in, w * math.sqrt(2.0) + 1e-9)

        # تكامل عددي عالي الدقة على نصف القطر (200 نقطة)
        rs = np.linspace(r_min, r_out_i, 200)
        alpha = (math.pi / 4.0) - np.arcsin(np.clip(w / rs, 0.0, 1.0))
        area = float(np.trapezoid(2.0 * rs * alpha, rs))
        moment = float(np.trapezoid(2.0 * (rs ** 2) * np.sin(alpha), rs))
        r_bar = moment / area

        rad = math.radians(angle)
        px = cx + r_bar * math.cos(rad)
        py = cy + r_bar * math.sin(rad)

        q1_metrics.append({
            "Area": round(area, 3),
            "Distance": round(math.hypot(px, py), 3),
            "Dist Port Profile": round(math.hypot(px - zone["centroid"][0], py - zone["centroid"][1]), 3),
            "Profile Area": zone["area"],
            "Profile Perim": zone["perim"],
        })

    total_port_area = 4.0 * sum(p["Area"] for p in q1_metrics)
    for p in q1_metrics:
        p["Total Port Area"] = round(total_port_area, 3)

    return {"q1_ports": q1_metrics, "total_port_area": round(total_port_area, 3)}


def evaluate_in_freecad(port_scales, base_cfg, export_step=False):
    cfg = dict(base_cfg)
    cfg["port_scales"] = [float(s) for s in port_scales]
    cfg["export_step"] = export_step

    with open("params_4cav.json", "w") as f:
        json.dump(cfg, f, indent=2)

    subprocess.run([FREECAD_PY, "fc_worker_4cav.py"], check=True, stdout=subprocess.DEVNULL)

    with open("metrics_4cav.json", "r") as f:
        return json.load(f)


def check_domain_all5(metrics, domain):
    """فحص نطاق التدريب على المتغيرات الخمسة كلها."""
    status = {}
    all_ok = True
    for col in FEATURE_COLS:
        vals = [p[col] for p in metrics["q1_ports"]]
        lo, hi = domain[col]
        ok = all(lo <= v <= hi for v in vals)
        status[col] = {"in_domain": ok, "actual_range": [round(min(vals), 2), round(max(vals), 2)], "train_range": [round(lo, 2), round(hi, 2)]}
        if not ok:
            all_ok = False
    return all_ok, status


def verify_sync(params_path="params_4cav.json", report_path="final_design_report.json"):
    p = json.load(open(params_path, encoding="utf-8"))
    r = json.load(open(report_path, encoding="utf-8"))
    b = r["stage_b_kbe_and_physics"]
    checks = {
        "bridge_w":  (p["bridge_w"],  b["bridge_w_mm"]["value"]),
        "T_m":       (p["T_m"],       b["T_m_mm"]["value"]),
        "T_c":       (p["T_c"],       b["T_c_mm"]["value"]),
        "weld_d":    (p["weld_d"],    b["weld_d_mm"]["value"]),
        "weld_r":    (p["weld_r"],    b["weld_r_mm"]["value"]),
        "bearing":   (p["bearing"],   b["bearing_avg_mm"]["value"]),
        "shrinkage": (p["shrinkage"], b["shrinkage_factor"]["value"]),
    }
    for k, (a, c) in checks.items():
        assert abs(a - c) < 1e-6, f"Sync mismatch in {k}: params={a} vs report={c}"
    print("VERIFY PASS: params_4cav.json == final_design_report.json (all 7 Stage-B fields matched)")


def main():
    print("1. Training CatBoost (4-cavity domain)...")
    cb_model, domain = train_catboost(EXCEL_PATH)

    with open("params_4cav.json", "r") as f:
        base_cfg = json.load(f)

    # مزامنة المرحلة ب أولاً
    stage_b_init = compute_stage_b_rules(
        W=base_cfg["W"], H=base_cfg["H"], wall=base_cfg["wall"],
        profile_zones=base_cfg["profile_zones"], n_cavities=4,
        D_die=base_cfg["D"], r_out_max=base_cfg["r_out"],
    )
    base_cfg["bridge_w"]  = stage_b_init["bridge_w_mm"]["value"]
    base_cfg["weld_d"]    = stage_b_init["weld_d_mm"]["value"]
    base_cfg["weld_r"]    = stage_b_init["weld_r_mm"]["value"]
    base_cfg["bearing"]   = stage_b_init["bearing_avg_mm"]["value"]
    base_cfg["T_m"]       = stage_b_init["T_m_mm"]["value"]
    base_cfg["T_c"]       = stage_b_init["T_c_mm"]["value"]
    base_cfg["relief"]    = stage_b_init["relief_steps_mm"]["value"][0]
    base_cfg["shrinkage"] = stage_b_init["shrinkage_factor"]["value"]

    # ---- مطابقة 2D مع FreeCAD قبل بدء الـ 20 جولة ----
    test_scales = [1.02, 1.05, 0.96, 0.99]
    m_fc = evaluate_in_freecad(test_scales, base_cfg, export_step=False)
    m_2d = evaluate_2d_exact(test_scales, base_cfg)
    max_area_diff = max(abs(a["Area"] - b["Area"]) for a, b in zip(m_fc["q1_ports"], m_2d["q1_ports"]))
    max_dist_diff = max(abs(a["Distance"] - b["Distance"]) for a, b in zip(m_fc["q1_ports"], m_2d["q1_ports"]))
    print(f"2. 2D vs FreeCAD check: max Area diff = {max_area_diff:.4f} mm² | max Dist diff = {max_dist_diff:.4f} mm")
    assert max_area_diff < 0.2 and max_dist_diff < 0.05, "2D geometry does not match FreeCAD!"

    def get_residuals(metrics):
        ports = metrics["q1_ports"]
        X_cur = np.array([[p[col] for col in FEATURE_COLS] for p in ports])
        actual = np.array([p["Area"] for p in ports])
        pred = cb_model.predict(X_cur)
        return actual, pred, actual - pred

    init_metrics = evaluate_2d_exact([1.0, 1.0, 1.0, 1.0], base_cfg)
    tpa_init = init_metrics["total_port_area"]
    tpa_lo, tpa_hi = tpa_init * (1.0 - TPA_TOL_PCT), tpa_init * (1.0 + TPA_TOL_PCT)
    print(f"3. Running {N_STARTS}-start Powell (2D fast) | Baseline TPA={tpa_init:.1f} mm² | ±2%=[{tpa_lo:.1f}, {tpa_hi:.1f}]")

    rng = np.random.default_rng(42)
    starts = [[1.0, 1.0, 1.0, 1.0]] + [rng.uniform(0.92, 1.08, size=4).tolist() for _ in range(N_STARTS - 1)]

    runs = []
    for idx, x0 in enumerate(starts, 1):
        evals = [0]

        def objective(port_scales):
            evals[0] += 1
            metrics = evaluate_2d_exact(port_scales, base_cfg)
            _, _, res = get_residuals(metrics)
            excess_res = np.maximum(0.0, np.abs(res) - BAND_OPT_MM2)
            loss_res = float(np.sum(excess_res ** 2))
            tpa = metrics["total_port_area"]
            tpa_excess = max(0.0, tpa_lo - tpa, tpa - tpa_hi)
            return loss_res + 10.0 * (tpa_excess ** 2)

        res_opt = minimize(
            objective, x0=x0, method="Powell",
            bounds=BOUNDS, options={"maxiter": 8, "ftol": 1e-2},
        )
        m = evaluate_2d_exact(res_opt.x, base_cfg)
        act, _, r_vec = get_residuals(m)
        max_abs_res = float(np.max(np.abs(r_vec)))
        tpa_drift_pct = 100.0 * (m["total_port_area"] - tpa_init) / tpa_init
        converged = (max_abs_res <= BAND_EVAL_MM2) and (abs(tpa_drift_pct) <= TPA_TOL_PCT * 100.0 + 0.05)

        runs.append({
            "run": idx,
            "x0": [round(v, 4) for v in x0],
            "scales": [round(float(s), 4) for s in res_opt.x],
            "A1": round(float(act[0]), 2), "A2": round(float(act[1]), 2),
            "A3": round(float(act[2]), 2), "A4": round(float(act[3]), 2),
            "max_abs_res": round(max_abs_res, 2),
            "tpa": round(m["total_port_area"], 2),
            "tpa_drift_pct": round(tpa_drift_pct, 2),
            "evals": evals[0],
            "converged": converged,
        })

    # حفظ كل الجولات في CSV
    df_runs = pd.DataFrame(runs)
    df_runs.to_csv("multistart_20_runs.csv", index=False)

    conv_df = df_runs[df_runs["converged"]]
    n_conv = len(conv_df)
    n_fail = N_STARTS - n_conv

    # اختيار الوسيط كمرجع صادق وأفضل جولة للتصدير
    best_row = conv_df.sort_values("max_abs_res").iloc[0] if n_conv > 0 else df_runs.sort_values("max_abs_res").iloc[0]
    best_scales = best_row["scales"]

    # ---- التحقق النهائي بـ FreeCAD وتصدير STEP ----
    r_out_max = float(base_cfg["r_out"] * max(best_scales))
    stage_b_final = compute_stage_b_rules(
        W=base_cfg["W"], H=base_cfg["H"], wall=base_cfg["wall"],
        profile_zones=base_cfg["profile_zones"], n_cavities=4,
        D_die=base_cfg["D"], r_out_max=r_out_max,
    )
    base_cfg["weld_r"] = stage_b_final["weld_r_mm"]["value"]
    # ---- التحقق النهائي بـ FreeCAD وتصدير STEP ----
    r_out_max = float(base_cfg["r_out"] * max(best_scales))
    stage_b_final = compute_stage_b_rules(
        W=base_cfg["W"], H=base_cfg["H"], wall=base_cfg["wall"],
        profile_zones=base_cfg["profile_zones"], n_cavities=4,
        D_die=base_cfg["D"], r_out_max=r_out_max,
    )
    base_cfg["weld_r"] = stage_b_final["weld_r_mm"]["value"]
    base_cfg["T_m"]    = stage_b_final["T_m_mm"]["value"]   # <--- أضف هذا السطر هنا

    final_metrics = evaluate_in_freecad(best_scales, base_cfg, export_step=True)
    final_metrics = evaluate_in_freecad(best_scales, base_cfg, export_step=True)
    all5_ok, domain_details = check_domain_all5(final_metrics, domain)
    f_act, _, f_res = get_residuals(final_metrics)

    conv_stats = {
        "n_starts": N_STARTS,
        "converged_count": int(n_conv),
        "failed_count": int(n_fail),
        "failure_rate_pct": round(100.0 * n_fail / N_STARTS, 1),
        "median_max_abs_res_mm2": round(float(conv_df["max_abs_res"].median()), 2) if n_conv else None,
        "max_abs_res_range_mm2": [round(float(conv_df["max_abs_res"].min()), 2), round(float(conv_df["max_abs_res"].max()), 2)] if n_conv else None,
        "tpa_range_converged_mm2": [round(float(conv_df["tpa"].min()), 1), round(float(conv_df["tpa"].max()), 1)] if n_conv else None,
        "port_area_ranges_converged_mm2": {
            f"P{i}": [round(float(conv_df[f"A{i}"].min()), 1), round(float(conv_df[f"A{i}"].max()), 1)]
            for i in range(1, 5)
        } if n_conv else None,
        "port_area_std_converged_mm2": [round(float(conv_df[f"A{i}"].std()), 1) for i in range(1, 5)] if n_conv else None,
    }

    final_report = {
        "profile": {"W_mm": base_cfg["W"], "H_mm": base_cfg["H"], "wall_mm": base_cfg["wall"], "n_cavities": 4},
        "stage_a_port_balancing": {
            "method": f"CatBoost + 20-start Powell (band{int(BAND_OPT_MM2)} + TPA ±{int(TPA_TOL_PCT*100)}%)",
            "all_5_features_in_domain": all5_ok,
            "domain_5_features": domain_details,
            "selected_best_run": int(best_row["run"]),
            "total_port_area_mm2": final_metrics["total_port_area"],
            "q1_port_scales": best_scales,
            "q1_port_areas_mm2": [round(float(a), 2) for a in f_act],
            "q1_residuals_mm2": [round(float(v), 2) for v in f_res],
            "max_abs_residual_mm2": round(float(np.max(np.abs(f_res))), 2),
            "interference_mm3": final_metrics["interference_mm3"],
            "step_files": ["out_4cav_mandrel.step", "out_4cav_cap.step"],
        },
        "multistart_20_summary_converged_only": conv_stats,
        "stage_b_kbe_and_physics": stage_b_final,
    }

    with open("final_design_report.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    verify_sync()
    print("\n================ FINAL 20-START VERIFIED SUMMARY ================")
    print(f"Converged Runs          : {n_conv}/{N_STARTS} (Failed: {n_fail}/{N_STARTS} = {conv_stats['failure_rate_pct']}%)")
    print(f"Converged max|res|      : Median={conv_stats['median_max_abs_res_mm2']} mm² | Range={conv_stats['max_abs_res_range_mm2']} mm²")
    print(f"Converged Port Ranges   : {conv_stats['port_area_ranges_converged_mm2']}")
    print(f"Converged Port Std (mm²): {conv_stats['port_area_std_converged_mm2']}")
    print(f"All 5 Features In-Domain: {all5_ok}")
    for col, d in domain_details.items():
        if not d["in_domain"]:
            print(f"   [OUT OF DOMAIN] {col}: actual={d['actual_range']} vs train={d['train_range']}")
    print(f"FreeCAD Best Run #{int(best_row['run'])}    : Areas={np.round(f_act, 1)} | max|res|={final_report['stage_a_port_balancing']['max_abs_residual_mm2']} mm²")
    print(f"FreeCAD Interference    : {final_metrics['interference_mm3']} mm³")
    print("Saved Files             : multistart_20_runs.csv, final_design_report.json, out_4cav_*.step")
    print("=================================================================")



if __name__ == "__main__":
    main()