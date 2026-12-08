import json
import FreeCAD
import Part

p = json.load(open("params_4cav.json", encoding="utf-8"))
r = json.load(open("final_design_report.json", encoding="utf-8"))

mandrel = Part.read("out_4cav_mandrel.step")
cap = Part.read("out_4cav_cap.step")

bb_m = mandrel.BoundBox
bb_c = cap.BoundBox
inter_vol = mandrel.common(cap).Volume

print(f"Mandrel STEP | Vol={mandrel.Volume:.1f} mm³ | X=[{bb_m.XMin:.1f},{bb_m.XMax:.1f}] | Z=[{bb_m.ZMin:.1f},{bb_m.ZMax:.1f}] (expected T_m={p['T_m']})")
print(f"Cap STEP     | Vol={cap.Volume:.1f} mm³ | X=[{bb_c.XMin:.1f},{bb_c.XMax:.1f}] | Z=[{bb_c.ZMin:.1f},{bb_c.ZMax:.1f}] (expected T_c={p['T_c']})")
print(f"STEP Common  | Interference={inter_vol:.4f} mm³")

mandrel_h = bb_m.ZMax - bb_m.ZMin
cap_h = bb_c.ZMax - bb_c.ZMin

assert abs((bb_m.XMax - bb_m.XMin) - p["D"]) < 0.2, "Mandrel diameter mismatch!"
assert mandrel_h > p["T_m"], f"Mandrel height ({mandrel_h:.2f}) should exceed T_m ({p['T_m']}) due to core nose!"
assert abs(cap_h - p["T_c"]) < 0.2, f"Cap height mismatch: {cap_h:.2f} vs {p['T_c']}"
assert inter_vol < 1e-3, f"STEP interference detected: {inter_vol}"
print(f"STEP VERIFY PASS: D={bb_m.XMax - bb_m.XMin:.1f} mm, Mandrel_H={mandrel_h:.2f} mm (T_m={p['T_m']} + nose), Cap_H={cap_h:.2f} mm, Interference={inter_vol:.4f} mm³")