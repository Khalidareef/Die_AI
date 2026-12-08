import json
import subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from catboost import CatBoostRegressor

FREECAD_CMD = r"C:\Users\abm11\Downloads\FreeCAD_1.1.4-Windows-x86_64-py311\FreeCAD_1.1.4-Windows-x86_64-py311\bin\python.exe"
EXCEL_PATH = "Porthole Design Data.xlsx"
FEATURE_COLS = ["Distance", "Total Port Area", "Profile Area", "Profile Perim", "Dist Port Profile"]


def train_catboost_model(excel_path):
    df = pd.read_excel(excel_path)
    df.columns = [c.strip() for c in df.columns]
    X = df[FEATURE_COLS].values
    y = df["Area"].values

    model = CatBoostRegressor(
        iterations=400,
        learning_rate=0.05,
        depth=6,
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    )
    model.fit(X, y)
    return model


def evaluate_in_freecad(port_scales, base_cfg, export_step=False):
    cfg = dict(base_cfg)
    cfg["port_scales"] = [float(s) for s in port_scales]
    cfg["export_step"] = export_step

    with open("params.json", "w") as f:
        json.dump(cfg, f, indent=2)

    subprocess.run([FREECAD_CMD, "fc_worker.py"], check=True, stdout=subprocess.DEVNULL)

    with open("metrics.json", "r") as f:
        return json.load(f)


def main():
    print("1. Training CatBoost on Porthole Design Data.xlsx...")
    cb_model = train_catboost_model(EXCEL_PATH)

    with open("params.json", "r") as f:
        base_cfg = json.load(f)

    # تقييم التصميم المبدئي قبل التحسين
    init_scales = [1.0, 1.0, 1.0, 1.0]
    init_metrics = evaluate_in_freecad(init_scales, base_cfg, export_step=False)
    target_total_area = init_metrics["total_port_area"]

    def get_residuals(metrics):
        ports = metrics["ports"]
        X_cur = np.array([[p[col] for col in FEATURE_COLS] for p in ports])
        actual = np.array([p["Area"] for p in ports])
        pred = cb_model.predict(X_cur)
        return actual, pred, actual - pred

    init_actual, init_pred, init_res = get_residuals(init_metrics)
    print(f"\nInitial Total Port Area : {target_total_area:.1f} mm²")
    print(f"Initial Residuals (mm²) : {np.round(init_res, 2)}")
    print(f"Initial Max |Residual|  : {np.max(np.abs(init_res)):.2f} mm²")

    print("\n2. Running coupled OR + CatBoost + FreeCAD optimization...")
    eval_count = [0]

    def objective(port_scales):
        eval_count[0] += 1
        metrics = evaluate_in_freecad(port_scales, base_cfg, export_step=False)
        _, _, residuals = get_residuals(metrics)
        sum_penalty = 10.0 * (metrics["total_port_area"] - target_total_area) ** 2
        loss = float(np.sum(residuals ** 2))
        if eval_count[0] % 5 == 0:
            print(f"   Eval {eval_count[0]:2d} | scales={np.round(port_scales, 3)} | max|res|={np.max(np.abs(residuals)):.2f} mm²")
        return loss

    bounds = [(0.65, 1.25)] * 4
    res = minimize(
        objective,
        x0=init_scales,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 15, "ftol": 1e-2},
    )

    # التقييم النهائي وتصدير ملفات STEP للتصميم المتوازن
    final_metrics = evaluate_in_freecad(res.x, base_cfg, export_step=True)
    final_actual, final_pred, final_res = get_residuals(final_metrics)

    print("\n================ FINAL BALANCED DIE ================")
    print(f"Optimal Port Scales     : {np.round(res.x, 4)}")
    print(f"Final Port Areas (mm²)  : {np.round(final_actual, 2)}")
    print(f"Final Residuals (mm²)   : {np.round(final_res, 2)}")
    print(f"Final Max |Residual|    : {np.max(np.abs(final_res)):.2f} mm²")
    print(f"Interference (mm³)      : {final_metrics['interference_mm3']}")
    print("Exported balanced STEP files: out_mandrel.step, out_cap.step")
    print("====================================================")


if __name__ == "__main__":
    main()