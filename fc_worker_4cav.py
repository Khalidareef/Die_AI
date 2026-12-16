import json
import math
import sys
import FreeCAD as App  # type: ignore
import Part            # type: ignore

V = App.Vector


def box_at(w, h, d, cx, cy, z0):
    return Part.makeBox(w, h, d, V(cx - w / 2.0, cy - h / 2.0, z0))


def make_porthole_4cav(
    W=40.0, H=27.0, wall=1.6, D=260.0, T_m=55.0, T_c=45.0,
    cx=48.0, cy=48.0, r_in=22.0, r_out=42.0, bridge_w=12.0,
    weld_r=46.0, weld_d=15.0, bearing=6.0, relief=2.0,
    port_scales=None, shrinkage=1.012
):
    W_hot = W * shrinkage
    H_hot = H * shrinkage
    inner_w = (W - 2.0 * wall) * shrinkage
    inner_h = (H - 2.0 * wall) * shrinkage
    

    # بناء الربع الأول (Q1) عند (+cx, +cy)
    # ترتيب المنافذ حول مركز التجويف: 0° (+X خارجي), 90° (+Y خارجي), 180° (-X داخلي), 270° (-Y داخلي)
    max_r = r_out * max(port_scales)
    L = 2.0 * max_r + 20.0

    b1 = Part.makeBox(L, bridge_w, T_m, V(-L / 2.0, -bridge_w / 2.0, 0))
    b2 = b1.copy()
    b1.rotate(V(0, 0, 0), V(0, 0, 1), 45)
    b2.rotate(V(0, 0, 0), V(0, 0, 1), -45)
    b1.translate(V(cx, cy, 0))
    b2.translate(V(cx, cy, 0))

    inner_cyl = Part.makeCylinder(r_in, T_m, V(cx, cy, 0))
    sector_angles = [0, 90, 180, 270]
    q1_ports = []

    for angle, scale in zip(sector_angles, port_scales):
        r_out_i = min(r_out * scale, min(cx, cy) - 3.0 if angle in (180, 270) else (D / 2.0) - math.hypot(cx, cy) + 25.0)
        r_out_i = max(r_out_i, r_in + 4.0)

        ring_i = Part.makeCylinder(r_out_i, T_m, V(cx, cy, 0)).cut(inner_cyl)
        wedge = Part.makeCylinder(r_out_i + 2.0, T_m, V(0, 0, 0), V(0, 0, 1), 90)
        wedge.rotate(V(0, 0, 0), V(0, 0, 1), angle - 45)
        wedge.translate(V(cx, cy, 0))

        port_i = ring_i.common(wedge).cut(b1).cut(b2)
        q1_ports.append(port_i)

    # عكس الـ 4 منافذ على الأرباع الأربعة (16 منفذ إجمالي)
    all_ports = []
    for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
        for p in q1_ports:
            p_copy = p.copy()
            if sx == -1:
                p_copy = p_copy.mirror(V(0, 0, 0), V(1, 0, 0))
            if sy == -1:
                p_copy = p_copy.mirror(V(0, 0, 0), V(0, 1, 0))
            all_ports.append(p_copy)

    # ترتيب السريان (+Z): غرفة اللحام ثم bearing ثم relief
    z_bear = T_m + weld_d              # بداية الـ bearing
    z_rel = z_bear + bearing           # بداية الـ relief

    # ---------- Mandrel (الـ 4 تجاويف) ----------
    plate = Part.makeCylinder(D / 2.0, T_m)
    for p in all_ports:
        plate = plate.cut(p)

    mandrel = plate
    core_z0 = T_m - 5.0
    core_h = z_rel + 1.0 - core_z0     # القلب ينتهي بعد الـ bearing بـ 1 mm
    for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
        nose = box_at(inner_w, inner_h, core_h, sx * cx, sy * cy, core_z0)
        mandrel = mandrel.fuse(nose)

    # ---------- Cap (الـ 4 تجاويف) ----------
    cap = Part.makeCylinder(D / 2.0, T_c, V(0, 0, T_m))
    rel_h = T_m + T_c - z_rel + 1.0    # حتى وجه الخروج
    for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
        cap = cap.cut(Part.makeCylinder(weld_r, weld_d + 1.0, V(sx * cx, sy * cy, T_m - 1.0)))
        cap = cap.cut(box_at(W_hot, H_hot, bearing + 1.0, sx * cx, sy * cy, z_bear - 1.0))
        cap = cap.cut(box_at(W_hot + 2.0 * relief, H_hot + 2.0 * relief, rel_h, sx * cx, sy * cy, z_rel))

    return mandrel, cap, q1_ports


def dist_2d(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def run_freecad_evaluation(params_path="params_4cav.json", out_path="metrics_4cav.json"):
    with open(params_path, "r") as f:
        cfg = json.load(f)

    mandrel, cap, q1_ports = make_porthole_4cav(
        W=cfg["W"], H=cfg["H"], wall=cfg["wall"], D=cfg["D"],
        T_m=cfg["T_m"], T_c=cfg["T_c"], cx=cfg["cx"], cy=cfg["cy"],
        r_in=cfg["r_in"], r_out=cfg["r_out"], bridge_w=cfg["bridge_w"],
        weld_r=cfg["weld_r"], weld_d=cfg["weld_d"],
        bearing=cfg["bearing"], relief=cfg["relief"],
        port_scales=cfg["port_scales"],
        shrinkage=cfg.get("shrinkage", 1.012),
    )

    T_m = cfg["T_m"]
    die_center = (0.0, 0.0)
    profile_zones = cfg["profile_zones"]  # الـ 4 مناطق للربع الأول

    q1_metrics = []
    for solid, zone in zip(q1_ports, profile_zones):
        area = float(solid.Volume / T_m)
        c = solid.Solids[0].CenterOfMass if solid.Solids else solid.BoundBox.Center
        port_xy = (c.x, c.y)
        q1_metrics.append({
            "Area": round(area, 3),
            "Distance": round(dist_2d(port_xy, die_center), 3),
            "Dist Port Profile": round(dist_2d(port_xy, zone["centroid"]), 3),
            "Profile Area": zone["area"],
            "Profile Perim": zone["perim"],
        })

    # المساحة الكلية للـ 16 منفذ = 4 × مجموع الربع الأول
    total_port_area = 4.0 * sum(p["Area"] for p in q1_metrics)
    for p in q1_metrics:
        p["Total Port Area"] = round(total_port_area, 3)

    if cfg.get("export_step", False):
        mandrel.exportStep("out_4cav_mandrel.step")
        cap.exportStep("out_4cav_cap.step")

    # ---------- فحص الحاوية (بالتماثل يكفي الربع الأول) ----------
    R_c = cfg.get("D_container", 187.0) / 2.0
    disk = Part.makeCylinder(R_c, T_m)
    outside_pct = 100.0 * sum(p.cut(disk).Volume for p in q1_ports) / sum(p.Volume for p in q1_ports)
    weld_reach = math.hypot(cfg["cx"], cfg["cy"]) + cfg["weld_r"]
    if outside_pct > 0.01 or weld_reach > R_c:
        msg = (f"CONTAINER CHECK FAILED: {outside_pct:.1f}% of port area outside; "
               f"weld chamber reaches r={weld_reach:.1f} mm > {R_c:.1f} mm")
        if cfg.get("strict_container", False):
            raise ValueError(msg)
        print("WARNING: " + msg, file=sys.stderr)

    result = {
        "q1_ports": q1_metrics,
        "total_port_area": round(total_port_area, 3),
        "mandrel_valid": bool(mandrel.isValid()),
        "cap_valid": bool(cap.isValid()),
        "interference_mm3": round(float(mandrel.common(cap).Volume), 4),
        "port_area_outside_container_pct": round(outside_pct, 2),
        "weld_chamber_max_radius_mm": round(weld_reach, 2),
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)


run_freecad_evaluation()