"""
check_vs_paper_tables.py

External check of the retrained CatBoost against numbers PUBLISHED in
Llorca-Schenk et al. (2023), Expert Systems with Applications 222, 119808:
  Table 1 / Table 2  : two single-port examples (true, predicted)
  Table 3 + Table 4  : initial design of the example die and the paper's model output
  Table 5 + Table 6  : improved design and the paper's model output

Part A: does our model (same data, our hyper-parameters, 10 seeds) reproduce
        the paper's predictions, and how large is the gap?
Part B: does it rank the paper's improved design as better than the initial one?
Part C: starting from the paper's feature values (geometry held at Table 5),
        where do the zero-residual areas land, versus the paper's final areas?
        (Simplification: Distance / Profile / Dist-Port-Profile fixed, only the
        four areas and Total Port Area = 4*sum(areas) move.)

Run next to or_freecad_loop_4cav.py and the Excel:  python check_vs_paper_tables.py
"""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import differential_evolution

from or_freecad_loop_4cav import EXCEL_PATH, FEATURE_COLS

# columns: Distance, Profile Area, Profile Perimeter, Total Port Area, Dist Port Profile
T3 = dict(area=[599.59, 599.59, 953.12, 855.61],
          X=[[43.17, 40.84, 55.49, 12031.63, 12.68],
             [43.17, 40.90, 55.88, 12031.63, 12.72],
             [81.46, 99.06, 121.75, 12031.63, 11.93],
             [80.32, 40.90, 55.88, 12031.63, 15.94]],
          paper_pred=[637.01, 633.25, 911.03, 826.13])          # Table 4
T5 = dict(area=[610.16, 610.16, 879.00, 797.12],
          X=[[43.20, 40.84, 55.49, 11585.76, 12.83],
             [43.20, 40.90, 55.88, 11585.76, 12.87],
             [80.59, 99.06, 121.75, 11585.76, 10.98],
             [79.63, 40.90, 55.88, 11585.76, 15.44]],
          paper_pred=[610.90, 608.00, 878.14, 795.86])          # Table 6
EX = dict(area=[813.7, 603.1],
          X=[[84.2, 74.4, 116.2, 11184.6, 10.3],
             [42.2, 32.4, 56.0, 9577.4, 12.9]],
          paper_pred=[817.9, 562.4])                            # Tables 1, 2
CUTS = [(2.75, "Q1"), (5.66, "Q2"), (9.95, "Q3"), (47.64, "Q4")]  # paper's cut-offs


def qclass(r):
    for c, name in CUTS:
        if abs(r) <= c:
            return name
    return ">Q4"


def main():
    df = pd.read_excel(EXCEL_PATH)
    df.columns = [c.strip() for c in df.columns]
    X, y = df[FEATURE_COLS].values, df["Area"].values
    models = []
    for s in range(10):
        m = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6,
                              random_seed=100 + s, verbose=0, allow_writing_files=False)
        m.fit(X, y)
        models.append(m)

    print("== A. Our model vs the paper's published predictions ==")
    for name, T in (("Table 3/4 (initial)", T3), ("Table 5/6 (improved)", T5), ("Tables 1/2", EX)):
        P = np.array([m.predict(np.array(T["X"])) for m in models])        # 10 x n
        mean, sd = P.mean(0), P.std(0)
        print(f"\n{name}")
        print("  actual | paper pred | ours mean+-sd | ours-paper | our |res| (class) | paper |res|")
        for i, a in enumerate(T["area"]):
            pp = T["paper_pred"][i]
            r_our, r_pap = a - mean[i], a - pp
            print(f"  {a:7.2f} | {pp:10.2f} | {mean[i]:7.2f}+-{sd[i]:4.1f} | {mean[i]-pp:+9.2f} | "
                  f"{abs(r_our):6.2f} ({qclass(r_our):>3}) | {abs(r_pap):6.2f}")

    print("\n== B. Does our model prefer the paper's improved design? ==")
    for name, T in (("initial", T3), ("improved", T5)):
        res = np.array([np.abs(np.array(T["area"]) - m.predict(np.array(T["X"]))) for m in models])
        print(f"  {name:9s}: mean max|res| = {res.max(1).mean():6.2f}  "
              f"(per-model range {res.max(1).min():.1f}..{res.max(1).max():.1f})")

    print("\n== C. Zero-residual areas on the paper's final geometry vs paper's final areas ==")
    Xf = np.array(T5["X"], dtype=float)
    paper_final = np.array(T5["area"])
    sols = []
    for k, m in enumerate(models):
        def obj(a):
            Xc = Xf.copy()
            Xc[:, 3] = 4.0 * np.sum(a)                    # Total Port Area follows the areas
            return float(np.max(np.abs(a - m.predict(Xc))))
        r = differential_evolution(obj, [(450, 1100)] * 4, seed=k, maxiter=60, popsize=12,
                                   tol=1e-3, polish=False)
        sols.append(r.x)
    S = np.array(sols)
    print("  port | paper final | ours median (p10..p90) | median - paper")
    for i in range(4):
        p10, p90 = np.percentile(S[:, i], [10, 90])
        print(f"   {i+1}   | {paper_final[i]:10.2f} | {np.median(S[:, i]):8.1f} ({p10:.0f}..{p90:.0f}) | "
              f"{np.median(S[:, i]) - paper_final[i]:+8.1f}")
    sh = 100 * S / S.sum(1, keepdims=True)
    shp = 100 * paper_final / paper_final.sum()
    print("  share %  paper:", np.round(shp, 2), " ours:", np.round(sh.mean(0), 2),
          " sd(pp):", np.round(sh.std(0), 2))


if __name__ == "__main__":
    main()