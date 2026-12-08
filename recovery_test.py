import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from catboost import CatBoostRegressor

# --- إعدادات الاختبار ---
EXCEL_PATH = "Porthole Design Data.xlsx"
PERTURB_PCT = 0.15       # نسبة التشويش (±15%)
TOLERANCE_MM2 = 25.0     # تسامح الورقة البحثية (±25 مم²)
N_SPLITS = 10            # عدد مجموعات الـ GroupKFold
SEED = 42


def load_and_group_data(path):
    df = pd.read_excel(path)
    # تنظيف أسماء الأعمدة من أي مسافات زائدة
    df.columns = [c.strip() for c in df.columns]

    # تجميع الصفوف المتتالية التي لها نفس Total Port Area كاسطمبة واحدة
    total_col = "Total Port Area"
    df["die_id"] = (df[total_col] != df[total_col].shift()).cumsum()
    return df


def optimize_die_ports(model, die_df, feature_cols, init_areas, total_scale):
    """
    طبقة الـ OR: إيجاد مساحات المنافذ التي تقلل مجموع مربعات بواقي التوازن
    (A_i - f_model(X_i))^2 باستخدام التحسين المقيّد.
    """
    base_X = die_df[feature_cols].copy().reset_index(drop=True)
    idx_total = feature_cols.index("Total Port Area")

    # حدود آمنة للمساحات (±50% من القيمة المشوّشة مع حد أدنى موجب)
    bounds = [(max(10.0, a * 0.5), a * 1.5) for a in init_areas]

    target_sum = float(np.sum(init_areas))  # أو np.sum(true_areas) لاختبار إعادة التوزيع المثالية

    def objective(areas):
        X_cur = base_X.values.copy()
        X_cur[:, idx_total] = np.sum(areas) * total_scale
        preds = model.predict(X_cur)
        residuals = areas - preds
        # عقوبة لمنع انجراف المساحة الكلية أثناء الموازنة
        sum_penalty = 10.0 * (np.sum(areas) - target_sum) ** 2
        return float(np.sum(residuals ** 2) + sum_penalty)

    res = minimize(
        objective,
        x0=init_areas,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 200, "ftol": 1e-4},
    )
    return res.x


def run_recovery_test():
    rng = np.random.default_rng(SEED)
    df = load_and_group_data(EXCEL_PATH)

    target_col = "Area"
    # استبعاد عمود الهدف ومعرّف الصف ومعرّف الاسطمبة
    exclude = {target_col, "DIE", "die_id", "Perimeter", "Perim_Tot"}
    feature_cols = [c for c in df.columns if c not in exclude]

    print(f"Loaded {len(df)} ports across {df['die_id'].nunique()} dies.")
    print(f"Features used: {feature_cols}\n")

    X = df[feature_cols].values
    y = df[target_col].values
    groups = df["die_id"].values

    gkf = GroupKFold(n_splits=N_SPLITS)

    records = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), 1):
        X_train, y_train = X[train_idx], y[train_idx]

        # 1. تدريب النموذج الخطي (Baseline)
        lin_model = LinearRegression()
        lin_model.fit(X_train, y_train)

        # 2. تدريب CatBoost
        cb_model = CatBoostRegressor(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=SEED,
            verbose=0,
            allow_writing_files=False,  # <-- Add this line
        )
        cb_model.fit(X_train, y_train)

        # اختبار كل اسطمبة في مجموعة الاختبار (لم يرها الموديل في التدريب)
        test_df = df.iloc[test_idx]
        for die_id, die_df in test_df.groupby("die_id"):
            true_areas = die_df[target_col].values.astype(float)
            orig_total = die_df["Total Port Area"].iloc[0]
            total_scale = orig_total / np.sum(true_areas) if np.sum(true_areas) > 0 else 1.0

            # تشويش المساحات بنسبة ±15%
            noise = rng.uniform(-PERTURB_PCT, PERTURB_PCT, size=len(true_areas))
            perturbed_areas = true_areas * (1.0 + noise)

            # استرجاع المساحات باستخدام OR + Linear
            rec_lin = optimize_die_ports(lin_model, die_df, feature_cols, perturbed_areas, total_scale)

            # استرجاع المساحات باستخدام OR + CatBoost
            rec_cb = optimize_die_ports(cb_model, die_df, feature_cols, perturbed_areas, total_scale)

            for i in range(len(true_areas)):
                records.append({
                    "die_id": die_id,
                    "true_area": true_areas[i],
                    "perturbed_err": abs(perturbed_areas[i] - true_areas[i]),
                    "linear_or_err": abs(rec_lin[i] - true_areas[i]),
                    "catboost_or_err": abs(rec_cb[i] - true_areas[i]),
                })

        print(f"Completed Fold {fold}/{N_SPLITS}")

    res_df = pd.DataFrame(records)

    def summarize(col_name):
        err = res_df[col_name].values
        mae = np.mean(err)
        rmse = np.sqrt(np.mean(err ** 2))
        within_tol = 100.0 * np.mean(err <= TOLERANCE_MM2)
        return mae, rmse, within_tol

    p_mae, p_rmse, p_tol = summarize("perturbed_err")
    l_mae, l_rmse, l_tol = summarize("linear_or_err")
    c_mae, c_rmse, c_tol = summarize("catboost_or_err")

    print("\n================ RECOVERY TEST RESULTS ================")
    print(f"{'Method':<22} | {'MAE (mm²)':<10} | {'RMSE (mm²)':<11} | {'Within ±25 mm²'}")
    print("-" * 66)
    print(f"{'Perturbed (±15%)':<22} | {p_mae:<10.2f} | {p_rmse:<11.2f} | {p_tol:>6.1f}%")
    print(f"{'OR + Linear':<22} | {l_mae:<10.2f} | {l_rmse:<11.2f} | {l_tol:>6.1f}%")
    print(f"{'OR + CatBoost':<22} | {c_mae:<10.2f} | {c_rmse:<11.2f} | {c_tol:>6.1f}%")
    print("=======================================================")

    res_df.to_csv("recovery_test_details.csv", index=False)
    print("Saved detailed port-level results to 'recovery_test_details.csv'.")


if __name__ == "__main__":
    run_recovery_test()