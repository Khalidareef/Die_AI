import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

EXCEL_PATH = "Porthole Design Data.xlsx"
FEATURE_COLS = ["Distance", "Profile Area", "Profile Perim", "Total Port Area", "Dist Port Profile"]
TARGET_COL = "Area"


def main():
    df = pd.read_excel(EXCEL_PATH)
    df.columns = [c.strip() for c in df.columns]

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    # تجميع الصفوف حسب الاسطمبة (باستخدام Total Port Area كمعرّف للاسطمبة)
    groups = df["Total Port Area"].round(2).astype(str).values
    n_dies = len(np.unique(groups))
    print(f"Loaded {len(df)} ports across {n_dies} unique dies.\n")

    models = {
        "CatBoost": lambda: CatBoostRegressor(
            iterations=400, learning_rate=0.05, depth=6,
            random_seed=42, verbose=0, allow_writing_files=False
        ),
        "GPR (Matern 5/2)": lambda: make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=C(1.0, (1e-2, 1e4)) * Matern(length_scale=np.ones(len(FEATURE_COLS)), nu=2.5)
                + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-3, 1e4)),
                n_restarts_optimizer=3, random_state=42, normalize_y=True
            )
        ),
        "SVR (RBF)": lambda: make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=500.0, epsilon=5.0, gamma="scale")
        ),
        "Poly2 + Ridge": lambda: make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            Ridge(alpha=10.0)
        ),
        "Linear (Baseline)": lambda: LinearRegression(),
    }

    gkf = GroupKFold(n_splits=10)
    preds = {name: np.zeros(len(df)) for name in models}

    for train_idx, test_idx in gkf.split(X, y, groups):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te = X[test_idx]
        for name, factory in models.items():
            m = factory()
            m.fit(X_tr, y_tr)
            preds[name][test_idx] = m.predict(X_te)

    # حساب RMSE لكل اسطمبة لاختبار Wilcoxon المزدوج ضد CatBoost
    die_rmse = {}
    unique_dies = np.unique(groups)
    for name in models:
        err = preds[name] - y
        die_rmse[name] = np.array([
            np.sqrt(np.mean(err[groups == d] ** 2)) for d in unique_dies
        ])

    print(f"{'Model':<18} | {'RMSE':>6} | {'MAE':>6} | {'p95':>6} | {'Max':>6} | {'±25mm²':>7} | {'vs CB (Wilcoxon p)':>18}")
    print("-" * 82)

    cb_die = die_rmse["CatBoost"]
    for name in models:
        abs_err = np.abs(preds[name] - y)
        rmse = np.sqrt(np.mean(abs_err ** 2))
        mae = np.mean(abs_err)
        p95 = np.percentile(abs_err, 95)
        mx = np.max(abs_err)
        in25 = 100.0 * np.mean(abs_err <= 25.0)

        if name == "CatBoost":
            p_str = "baseline"
        else:
            _, p_val = wilcoxon(die_rmse[name], cb_die)
            better = int(np.sum(die_rmse[name] < cb_die))
            p_str = f"p={p_val:.4f} ({better}/{n_dies} better)"

        print(f"{name:<18} | {rmse:6.2f} | {mae:6.2f} | {p95:6.1f} | {mx:6.1f} | {in25:6.1f}% | {p_str:>18}")


if __name__ == "__main__":
    main()