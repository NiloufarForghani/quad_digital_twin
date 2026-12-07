"""
analysis.py - Requirement checks and result export shared by the scenario scripts.
"""

import os
import numpy as np
from . import parameters as P


def window(res, t0, t1):
    return (res["t"] >= t0) & (res["t"] <= t1)


def phase_time(res, label, which=0):
    """(t_start, t_end) of the `which`-th phase with this label."""
    hits = [(a, b) for (name, a, b) in res["phases"] if name == label]
    return hits[which]


def common_checks(res):
    """Checks that apply to every scenario (ER3, ER4 and actuator limits)."""
    rows = []
    rows.append(("ER4: drone mass 0.1-10 kg", f"{P.MASS:.3f} kg", 0.1 <= P.MASS <= 10.0))
    rows.append(("ER3: battery never reached cut-off", f"min V = {res['V_batt'].min():.2f} V "
                 f"(cut-off {P.N_CELLS*P.V_CELL_MIN:.1f} V)", res["V_batt"].min() > P.N_CELLS * P.V_CELL_MIN))
    rows.append(("ER3: charge remaining at end", f"{100*res['soc'][-1]:.1f} %  ({res['energy_Wh'][-1]:.1f} Wh used)",
                 res["soc"][-1] > 0.2))
    imax = res["i_motor"].max()
    rows.append(("Motor current within 20 A ESC rating", f"max {imax:.1f} A", imax <= P.ESC_MAX_CURRENT + 1e-9))
    rows.append(("Battery current within 40C rating", f"max {res['I_batt'].max():.1f} A",
                 res["I_batt"].max() <= P.BATTERY_MAX_CURRENT))
    return rows


def print_table(title, rows):
    print("\n" + title)
    print("-" * 92)
    for name, value, ok in rows:
        flag = "PASS" if ok else ("FAIL" if ok is False else "info")
        print(f"  [{flag}] {name:<44s} {value}")
    print("-" * 92)


def export_csv(res, out_dir, name="timeseries.csv"):
    """Write the main time histories to CSV (for the report / Excel)."""
    os.makedirs(out_dir, exist_ok=True)
    s = res["state"]
    cols = {
        "t_s": res["t"],
        "x_m": s[:, 0], "y_m": s[:, 1], "z_m": s[:, 2],
        "x_cmd_m": res["ref_pos"][:, 0], "y_cmd_m": res["ref_pos"][:, 1], "z_cmd_m": res["ref_pos"][:, 2],
        "roll_deg": np.rad2deg(s[:, 5]), "pitch_deg": np.rad2deg(s[:, 4]), "yaw_deg": np.rad2deg(s[:, 3]),
        "u_mps": s[:, 6], "v_mps": s[:, 7], "w_mps": s[:, 8],
        "p_radps": s[:, 9], "q_radps": s[:, 10], "r_radps": s[:, 11],
        "vx_world_mps": res["v_world"][:, 0], "vy_world_mps": res["v_world"][:, 1], "vz_world_mps": res["v_world"][:, 2],
        **{f"rotor{i+1}_rpm": res["omega"][:, i] * 60 / (2 * np.pi) for i in range(4)},
        **{f"throttle{i+1}": res["throttle"][:, i] for i in range(4)},
        "V_batt": res["V_batt"], "I_batt_A": res["I_batt"], "soc": res["soc"],
    }
    step = max(1, int(round(0.02 / res["dt"])))           # write at 50 Hz
    data = np.column_stack(list(cols.values()))[::step]
    path = os.path.join(out_dir, name)
    np.savetxt(path, data, delimiter=",", header=",".join(cols.keys()), comments="", fmt="%.6g")
    return path
