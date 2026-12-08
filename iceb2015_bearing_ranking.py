import numpy as np
from scipy.stats import spearmanr

# البيانات الفعلية من Selvaggio et al. (2015), Fig. 2 & Table 7 (متوسط Billets 6-8)
OPENINGS_2015 = [
    {"id": "A-A", "L_straight": 7.5,  "L_choke": 7.5,  "angle": 2.0, "exp_cm": 313.67},
    {"id": "B-B", "L_straight": 15.0, "L_choke": 0.0,  "angle": 0.0, "exp_cm": 716.50},
    {"id": "C-C", "L_straight": 0.0,  "L_choke": 15.0, "angle": 2.0, "exp_cm": 180.00},
    {"id": "D-D", "L_straight": 0.0,  "L_choke": 15.0, "angle": 5.0, "exp_cm": 202.00},
    {"id": "E-E", "L_straight": 2.0,  "L_choke": 0.0,  "angle": 0.0, "exp_cm": 768.00},
    {"id": "F-F", "L_straight": 7.5,  "L_choke": 7.5,  "angle": 5.0, "exp_cm": 320.00},
]

def main():
    exp = np.array([o["exp_cm"] for o in OPENINGS_2015])
    # نموذج المقاومة الهيدروليكية المبسّط
    r_with_ang = np.array([o["L_straight"] + 3.0 * o["L_choke"] * (1.0 + 0.05 * o["angle"]) for o in OPENINGS_2015])
    r_len_only = np.array([o["L_straight"] + 3.0 * o["L_choke"] for o in OPENINGS_2015])

    rho_ang, p_ang = spearmanr(-r_with_ang, exp)
    rho_len, p_len = spearmanr(-r_len_only, exp)

    print(f"Model (length + angle) : Spearman rho = {rho_ang:.3f}, p = {p_ang:.4f}")
    print(f"Model (choke length)   : Spearman rho = {rho_len:.3f}, p = {p_len:.4f}")

if __name__ == "__main__":
    main()