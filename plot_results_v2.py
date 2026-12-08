import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
})

CSV_PATH = "recovery_v2_per_die.csv"
df = pd.read_csv(CSV_PATH)
scenarios = ["iid10", "iid20", "outer_heavy", "all_up10"]
scen_labels = ["IID ±10%", "IID ±20%", "Outer Heavy", "All Up +10%"]

# ---------------------------------------------------------
# 1. مقارنة Before / After / Floor لـ CatBoost عبر المتغيرات
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.0, 4.8))
x = np.arange(len(scenarios))
w = 0.18

cb = df[df.model == "CatBoost"]
before_m = [cb[(cb.scenario == s) & (cb.variant == "band25/free")]["rmse_before"].mean() for s in scenarios]
zero_f_m = [cb[(cb.scenario == s) & (cb.variant == "zero/free")]["rmse_after"].mean() for s in scenarios]
band_f_m = [cb[(cb.scenario == s) & (cb.variant == "band25/free")]["rmse_after"].mean() for s in scenarios]
band_a_m = [cb[(cb.scenario == s) & (cb.variant == "band25/anchor")]["rmse_after"].mean() for s in scenarios]
floor_m  = cb[cb.variant == "band25/free"]["rmse_floor"].mean()

ax.bar(x - 1.5*w, before_m, w, label="Before (Perturbed)", color="#95a5a6")
ax.bar(x - 0.5*w, zero_f_m, w, label="zero/free", color="#e74c3c", alpha=0.85)
ax.bar(x + 0.5*w, band_f_m, w, label="band25/free (Selected)", color="#2ecc71")
ax.bar(x + 1.5*w, band_a_m, w, label="band25/anchor", color="#3498db", alpha=0.85)
ax.axhline(floor_m, color="#2c3e50", linestyle="--", linewidth=1.4, label=f"band25/free Floor ({floor_m:.1f} mm²)")

ax.set_xticks(x)
ax.set_xticklabels(scen_labels)
ax.set_ylabel("Mean Per-Die RMSE (mm²)")
ax.set_title("CatBoost Recovery Performance Across Perturbation Scenarios (78 Unseen Dies)")
ax.set_ylim(0, 96)
ax.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig("fig_v2_1_scenarios_floor.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 2. توزيع الخطأ الكامل مع الأطراف (showfliers=True) + p95
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6), sharey=True)
for ax, s, title in zip(axes, ["iid20", "outer_heavy"], ["IID ±20%", "Outer Heavy (Systematic)"]):
    sub = cb[cb.scenario == s]
    v_list = ["zero/free", "band25/free", "band25/anchor"]
    data = [sub[sub.variant == v]["rmse_after"].values for v in v_list]

    bp = ax.boxplot(
        data, tick_labels=v_list, patch_artist=True,
        showfliers=True, flierprops=dict(marker="o", markersize=3.5, alpha=0.45),
        medianprops=dict(color="black", linewidth=1.6),
    )
    for patch, col in zip(bp["boxes"], ["#e74c3c", "#2ecc71", "#3498db"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)

    for i, vals in enumerate(data, 1):
        p95 = np.percentile(vals, 95)
        ax.plot(i, p95, marker="D", color="black", markersize=5.5, label="p95" if i == 1 else "")
        ax.annotate(f"p95={p95:.0f}", (i, p95), xytext=(6, 0), textcoords="offset points", fontsize=8.5)

    ax.set_title(title)
    ax.set_xlabel("Loop Variant")

axes[0].set_ylabel("Per-Die RMSE After Optimization (mm²)")
axes[0].legend(loc="upper right", fontsize=9)
fig.suptitle("Full Error Distribution Including Outliers and p95 (CatBoost)", y=1.01)
plt.tight_layout()
plt.savefig("fig_v2_2_tails_boxplot.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 3. مقارنة CatBoost مقابل Linear (band25/free) مع Wilcoxon p
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 4.6))
w = 0.34
cb_means, lin_means, pvals, wins = [], [], [], []

for s in scenarios:
    c = df[(df.model == "CatBoost") & (df.scenario == s) & (df.variant == "band25/free")].groupby("die")["rmse_after"].mean()
    l = df[(df.model == "Linear")   & (df.scenario == s) & (df.variant == "band25/free")].groupby("die")["rmse_after"].mean()
    cb_means.append(c.mean())
    lin_means.append(l.mean())
    pvals.append(wilcoxon(l - c).pvalue)
    wins.append(100.0 * (c < l).mean())

b1 = ax.bar(x - w/2, lin_means, w, label="Linear (band25/free)", color="#7f8c8d")
b2 = ax.bar(x + w/2, cb_means,  w, label="CatBoost (band25/free)", color="#27ae60")

for i, (lm, cm, p, win) in enumerate(zip(lin_means, cb_means, pvals, wins)):
    top = max(lm, cm) + 1.5
    ax.text(i, top, f"p={p:.3f}\n(CB {win:.0f}%)", ha="center", va="bottom", fontsize=8.5)

ax.set_xticks(x)
ax.set_xticklabels(scen_labels)
ax.set_ylim(0, max(lin_means + cb_means) + 14)
ax.set_ylabel("Mean Per-Die RMSE After (mm²)")
ax.set_title("Paired Comparison: CatBoost vs. Linear (band25/free, 78 Dies)")
ax.legend()
plt.tight_layout()
plt.savefig("fig_v2_3_catboost_vs_linear.png", dpi=300)
plt.close()

print("Saved: fig_v2_1_scenarios_floor.png, fig_v2_2_tails_boxplot.png, fig_v2_3_catboost_vs_linear.png")