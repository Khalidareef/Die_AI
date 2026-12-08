import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# إعدادات جودة الطباعة للرسالة
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

CSV_PATH = "recovery_test_details.csv"
TOLERANCE = 25.0

df = pd.read_csv(CSV_PATH)

methods = ["Perturbed (±15%)", "OR + Linear", "OR + CatBoost"]
cols = ["perturbed_err", "linear_or_err", "catboost_or_err"]
colors = ["#95a5a6", "#3498db", "#2ecc71"]

# ---------------------------------------------------------
# 1. Boxplot لتوزيع الأخطاء المطلقة
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
data = [df[c].values for c in cols]

bp = ax.boxplot(
    data,
    tick_labels=methods,
    patch_artist=True,
    showfliers=False,  # إخفاء القيم الشاذة المتطرفة لوضوح المقارنة
    medianprops=dict(color="black", linewidth=1.8),
)

for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax.axhline(TOLERANCE, color="#e74c3c", linestyle="--", linewidth=1.5, label=f"Paper Tolerance (±{TOLERANCE:.0f} mm²)")
ax.set_ylabel("Absolute Port Area Error (mm²)")
ax.set_title("Port Area Recovery Error Distribution Across 78 Unseen Dies")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("fig1_error_boxplot.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 2. منحنى التوزيع التراكمي (CDF)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.8))

for label, col, color in zip(methods, cols, colors):
    sorted_err = np.sort(df[col].values)
    cdf = 100.0 * np.arange(1, len(sorted_err) + 1) / len(sorted_err)
    ax.plot(sorted_err, cdf, label=label, color=color, linewidth=2.2)

ax.axvline(TOLERANCE, color="#e74c3c", linestyle="--", linewidth=1.5, label=f"±{TOLERANCE:.0f} mm² Threshold")
ax.set_xlim(0, 140)
ax.set_ylim(0, 100)
ax.set_xlabel("Absolute Error Threshold (mm²)")
ax.set_ylabel("Ports Within Threshold (%)")
ax.set_title("Cumulative Recovery Performance (GroupKFold Validation)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("fig2_error_cdf.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 3. مقارنة MAE و RMSE
# ---------------------------------------------------------
maes = [df[c].mean() for c in cols]
rmses = [np.sqrt(np.mean(df[c].values ** 2)) for c in cols]

x = np.arange(len(methods))
width = 0.34

fig, ax = plt.subplots(figsize=(7.5, 4.5))
b1 = ax.bar(x - width / 2, maes, width, label="MAE (mm²)", color="#34495e")
b2 = ax.bar(x + width / 2, rmses, width, label="RMSE (mm²)", color="#e67e22")

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9.5)

ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.set_ylabel("Error (mm²)")
ax.set_title("MAE and RMSE Comparison Before vs. After OR Optimization")
ax.legend()
plt.tight_layout()
plt.savefig("fig3_mae_rmse_summary.png", dpi=300)
plt.close()

print("Saved: fig1_error_boxplot.png, fig2_error_cdf.png, fig3_mae_rmse_summary.png")