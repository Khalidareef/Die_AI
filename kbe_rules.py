import math


def garofalo_flow_stress_aa6063(temp_c=480.0, strain_rate=1.0):
    """
    إجهاد الانسياب لـ AA6063 بمعادلة Garofalo (Sin-hyperbolic)
    المعاملات من ICEB 2015 Industrial Benchmark (Table 5).
    """
    A = 6.0632e12       # s^-1
    Q = 203399.0        # J/mol
    n = 5.1
    R = 8.314           # J/(mol.K)
    alpha = 0.0456      # MPa^-1

    T_k = temp_c + 273.15
    Z = strain_rate * math.exp(Q / (R * T_k))
    sigma_f = (1.0 / alpha) * math.asinh((Z / A) ** (1.0 / n))
    return sigma_f


def compute_stage_b_rules(
    W, H, wall, profile_zones, n_cavities=4,
    D_die=260.0, D_container=187.0, billet_len=500.0,
    ram_speed=5.0, temp_c=480.0, r_out_max=44.0,
    h13_yield_mpa=1000.0, target_sf=1.5
):
    """
    المرحلة ب (KBE): حساب معاملات الاسطمبة بمعادلات فيزيائية وقواعد موثّقة
    (Saha 2000, Miles 1997, Donati-Tomesani 2004, Van Ouwerkerk 2009, Llorca-Schenk 2023)،
    مع إرجاع (value, range, source) لكل معامل.
    """
    # 1. تعويض الانكماش الحراري لـ AA6063 (~1.2% عند ~500°C)
    shrinkage_factor = 1.012

    # 2. نسبة البثق ومعدل الانفعال وضغط البثق التحليلي (Saha 2000 + Garofalo)
    profile_area_one = sum(z["area"] for z in profile_zones)
    A_container = math.pi * (D_container ** 2) / 4.0
    ER = A_container / (n_cavities * profile_area_one)
    D_eq = math.sqrt(4.0 * n_cavities * profile_area_one / math.pi)

    # معدل الانفعال المتوسط (زاوية المنطقة الميتة 45°)
    eps_dot = (6.0 * ram_speed * (D_container ** 2) * math.log(ER)) / max(1.0, (D_container ** 3 - D_eq ** 3))
    sigma_f = garofalo_flow_stress_aa6063(temp_c=temp_c, strain_rate=max(0.05, eps_dot))

    # ضغط البثق التحليلي (تشكيل + احتكاك الكونتينر + معامل بورتهول 1.25)
    p_def = sigma_f * (0.8 + 1.2 * math.log(ER))
    tau_s = sigma_f / math.sqrt(3.0)
    p_fric = 4.0 * tau_s * (billet_len / D_container)
    p_extrusion_mpa = 1.25 * (p_def + p_fric)
    press_force_mn = (p_extrusion_mpa * A_container) / 1e6

    # 3. الجسور وغرفة اللحام (داخل المدى التقليدي للحفاظ على صلاحية المرحلة أ)
    bridge_w = max(10.0, min(14.0, round(0.045 * D_die, 1)))
    weld_angle_deg = 25.0  # المدى المنشور في Llorca-Schenk: 20-30°
    weld_d = max(12.0, min(22.0, round(max(14.5, 5.0 * wall), 1)))
    weld_r = round(r_out_max + 4.0, 1)

    # 4. معادلة الـ Bearing المتغيّر (Miles 1997) + تقريب DFM لخطوات 0.5 mm (Van Ouwerkerk 2009 Sec. 4.8)
    zone_dists = [math.hypot(z["centroid"][0], z["centroid"][1]) for z in profile_zones]
    r_max_prof = max(zone_dists)
    C1, C2 = 1.5, 0.04
    bearings_per_zone = []
    for i, (z, r_z) in enumerate(zip(profile_zones, zone_dists), 1):
        b_raw = max(2.5, round(C1 * wall + C2 * (r_max_prof - r_z), 2))
        b_step = round(b_raw * 2.0) / 2.0
        b_bridge_step = max(2.0, round((b_step * 0.85) * 2.0) / 2.0)
        bearings_per_zone.append({
            "zone": f"Q1_Z{i}",
            "r_mm": round(r_z, 1),
            "bearing_raw_mm": b_raw,
            "bearing_mm": b_step,
            "bearing_under_bridge_mm": b_bridge_step,
        })
    bearing_avg = round(sum(b["bearing_mm"] for b in bearings_per_zone) / len(bearings_per_zone), 2)
    bearing_choke_deg = 0.5          # Van Ouwerkerk 2009 Sec. 3.5.7 / Akeret 1988
    bearing_max_trans_deg = 45.0     # Van Ouwerkerk 2009 Sec. 4.10

    # 5. تقدير معيار Donati-Tomesani (K-criterion) لجودة اللحام
    p_weld_est = 0.35 * p_extrusion_mpa
    K_est = (p_weld_est / sigma_f) * (weld_d / max(wall, 1.0)) * 0.25

    # 6. فحص إجهاد الانحناء على الجسر + ضبط T_m تلقائياً لتحقيق SF >= target_sf
    # معامل 1.18 يضيف ~15% لمساهمة قوى القص في الـ Bearing (Van Ouwerkerk 2009 Sec. 3.6)
    shear_load_factor = 1.18
    p_struct_mpa = p_extrusion_mpa * shear_load_factor
    span = 2.0 * r_out_max
    load_per_mm = p_struct_mpa * (bridge_w + 0.5 * span) * 0.25
    M_max = (load_per_mm * (span ** 2)) / 8.0

    sigma_allow = h13_yield_mpa / target_sf
    Z_req = M_max / sigma_allow
    T_m_struct = math.sqrt((6.0 * Z_req) / bridge_w)
    T_m_base = max(50.0, round(0.22 * D_die, 1))
    T_m = max(T_m_base, math.ceil(T_m_struct * 2.0) / 2.0)

    Z_sec = (bridge_w * (T_m ** 2)) / 6.0
    sigma_bend = M_max / Z_sec
    sf_prelim = h13_yield_mpa / sigma_bend if sigma_bend > 0 else 99.0

    # سُمك الـ Cap والخلوص المتدرّج ومعامل مرونة H13 الساخن
    T_c = max(weld_d + bearing_avg + 15.0, round(0.18 * D_die, 1))
    relief_1, relief_2 = 2.0, 5.0
    h13_E_hot_gpa = 176.0  # Van Ouwerkerk 2009 Sec. 4.13.1

    return {
        "extrusion_ratio": {"value": round(ER, 2), "range": [10.0, 80.0], "source": "physics:Saha_2000"},
        "mean_strain_rate_s1": {"value": round(eps_dot, 3), "range": [0.1, 20.0], "source": "physics:Saha_2000"},
        "flow_stress_AA6063_MPa": {"value": round(sigma_f, 2), "range": [15.0, 45.0], "source": "physics:Garofalo_ICEB2015_Table5"},
        "est_extrusion_pressure_MPa": {"value": round(p_extrusion_mpa, 1), "range": [200.0, 650.0], "source": "physics:Saha_2000_porthole_est"},
        "est_press_force_MN": {"value": round(press_force_mn, 2), "range": [5.0, 40.0], "source": "physics:Saha_2000"},
        "shrinkage_factor": {"value": shrinkage_factor, "range": [1.010, 1.015], "source": "rule:KBE_AA6063_thermal_shrinkage"},
        "bridge_w_mm": {"value": bridge_w, "range": [10.0, 14.0], "source": "rule:Llorca-Schenk_2021_2023"},
        "bridge_profile_recommendation": {"value": "torpedo_tapered", "range": "wider_near_weld_chamber", "source": "rule:Van_Ouwerkerk_2009_Sec2.5.2"},
        "bridge_weld_angle_deg": {"value": weld_angle_deg, "range": [20.0, 30.0], "source": "rule:Llorca-Schenk_2021_2023"},
        "weld_d_mm": {"value": weld_d, "range": [12.0, 22.0], "source": "rule:Llorca-Schenk_2023 & KBE"},
        "weld_r_mm": {"value": weld_r, "range": [round(r_out_max + 3.0, 2), round(r_out_max + 6.0, 2)], "source": "rule:KBE_clearance"},
        "K_weld_prelim": {"value": round(K_est, 2), "range": [3.0, 15.0], "source": "check:Donati-Tomesani_2004_prelim (NOT FEA)"},
        "bearing_avg_mm": {"value": bearing_avg, "range": [round(1.5 * wall, 2), round(3.0 * wall, 2)], "source": "rule:Miles_1997 + Van_Ouwerkerk_2009_0.5mm_step"},
        "bearing_choke_deg": {"value": bearing_choke_deg, "range": [0.3, 1.0], "source": "rule:Van_Ouwerkerk_2009_Sec3.5.7_Akeret1988"},
        "bearing_max_transition_angle_deg": {"value": bearing_max_trans_deg, "range": [0.0, 45.0], "source": "rule:Van_Ouwerkerk_2009_Sec4.10_DFM"},
        "bearings_per_zone": {"value": bearings_per_zone, "range": "zone-dependent (0.5 mm steps)", "source": "rule:Miles_1997_b(r,t) + DFM"},
        "T_m_mm": {"value": T_m, "range": [45.0, 75.0], "source": "rule:KBE_mandrel_thickness_SF_sized"},
        "T_c_mm": {"value": T_c, "range": [35.0, 60.0], "source": "rule:KBE_cap_thickness"},
        "relief_steps_mm": {"value": [relief_1, relief_2], "range": [[1.5, 3.0], [4.0, 6.0]], "source": "rule:ICEB2015_167_48867_2+5"},
        "h13_elastic_modulus_hot_GPa": {"value": h13_E_hot_gpa, "range": [170.0, 185.0], "source": "ref:Van_Ouwerkerk_2009_Sec4.13.1"},
        "prelim_bridge_bending_MPa": {"value": round(sigma_bend, 1), "range": [0.0, round(sigma_allow, 1)], "source": "check:prelim_beam_H13_500C_x1.18_shear (NOT FEA)"},
        "prelim_safety_factor": {"value": round(sf_prelim, 2), "range": [target_sf, 10.0], "source": "check:prelim_H13_yield_ratio"},
    }