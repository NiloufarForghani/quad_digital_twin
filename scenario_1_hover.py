"""
Scenario 1 - Performance goal 1: hover 1 m above ground for 2 minutes.

Mission: idle on the ground (1 s) -> smooth vertical climb to 1 m (4 s) ->
         settle (3 s) -> hover at 1 m for 120 s.

Run:   python scenario_1_hover.py            (saves figures to results/scenario_1_hover)
       python scenario_1_hover.py --show     (also opens the figure windows)
"""

import os
import sys
import numpy as np

from drone import parameters as P
from drone.trajectory import Mission, Idle, Line, Hold
from drone.simulator import simulate
from drone import plotting as plot
from drone.analysis import common_checks, print_table, export_csv, window, phase_time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "scenario_1_hover")
HOVER_ALT = 1.0
HOVER_TIME = 120.0


def build_mission():
    return Mission([
        Idle([0, 0, 0], 0.0, 1.0, label="Idle"),
        Line([0, 0, 0], [0, 0, HOVER_ALT], 0.0, 4.0, label="Climb"),
        Hold([0, 0, HOVER_ALT], 0.0, 3.0, label="Settle"),
        Hold([0, 0, HOVER_ALT], 0.0, HOVER_TIME, label="Hover 120 s"),
    ])


def run(show=False):
    print("\n=== Scenario 1: hover at 1 m for 2 minutes ===")
    mission = build_mission()
    res = simulate(mission)

    t0, t1 = phase_time(res, "Hover 120 s")
    m = window(res, t0, t1)
    s = res["state"]
    z_err = s[m, 2] - HOVER_ALT
    drift = np.hypot(s[m, 0], s[m, 1])
    rows = [
        ("Goal 1: hover duration at 1 m", f"{res['t'][m][-1] - res['t'][m][0]:.1f} s", res['t'][m][-1] - res['t'][m][0] >= 120 - 1e-6),
        ("Goal 1: max altitude error during hover", f"{100*np.abs(z_err).max():.3f} cm", np.abs(z_err).max() < 0.05),
        ("Goal 1: RMS altitude error during hover", f"{100*np.sqrt(np.mean(z_err**2)):.3f} cm", None),
        ("Goal 1: max horizontal drift", f"{100*drift.max():.3f} cm", drift.max() < 0.05),
        ("Max |roll|, |pitch| during hover", f"{np.rad2deg(np.abs(s[m, 4:6]).max()):.4f} deg", None),
        ("Hover rotor speed / throttle", f"{res['omega'][m].mean()*60/2/np.pi:.0f} RPM / {100*res['throttle'][m].mean():.1f} %", None),
        ("Hover battery current / power", f"{res['I_batt'][m].mean():.1f} A / {np.mean(res['I_batt'][m]*res['V_batt'][m]):.0f} W", None),
        ("Predicted hover endurance (to 20 % SoC)", f"{0.8*P.CAPACITY_AH*P.BATTERY_EFFICIENCY/res['I_batt'][m].mean()*60:.1f} min", None),
    ] + common_checks(res)
    print_table("Scenario 1 results", rows)

    title = "Scenario 1 - hover 1 m for 2 min"
    paths = [plot.fig_com(res, title, OUT),
             plot.fig_euler(res, title, OUT),
             plot.fig_hover_detail(res, t0, t1, OUT),
             plot.fig_propulsion(res, title, OUT),
             export_csv(res, OUT)]
    print("Saved:\n  " + "\n  ".join(paths))
    plot.finish(show)
    return res


if __name__ == "__main__":
    run(show="--show" in sys.argv)
