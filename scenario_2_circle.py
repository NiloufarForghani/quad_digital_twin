"""
Scenario 2 - Performance goal 2: fly a circle of radius 2 m at 1 m altitude
at 0.5 m/s for at least 1 minute.

Mission: idle (1 s) -> climb to 1 m at the circle start point (2, 0) (4 s) -> settle (3 s)
         -> smooth speed-up (4 s) -> 3 full laps at constant 0.5 m/s (75.4 s)
         -> smooth slow-down (4 s) -> hover (4 s).

Each lap is 2*pi*2 m = 12.57 m -> 25.1 s at 0.5 m/s, so 3 laps = 75.4 s > 60 s.

Run:   python scenario_2_circle.py [--show]
"""

import os
import sys
import numpy as np

from drone.trajectory import Mission, Idle, Line, Hold, Circle
from drone.simulator import simulate
from drone import plotting as plot
from drone.analysis import common_checks, print_table, export_csv, window, phase_time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "scenario_2_circle")
R = 2.0
ALT = 1.0
SPEED = 0.5
LAPS = 3
CENTER = np.array([0.0, 0.0, ALT])


def build_mission():
    t_cruise = LAPS * 2 * np.pi * R / SPEED
    start = CENTER + np.array([R, 0.0, 0.0])
    circle = Circle(CENTER, R, SPEED, t_cruise, t_ramp=4.0, yaw=0.0, label="Circle")
    # where the circle ends after the slow-down ramp
    end = circle.sample(circle.duration).pos
    return Mission([
        Idle([R, 0, 0], 0.0, 1.0, label="Idle"),
        Line([R, 0, 0], start, 0.0, 4.0, label="Climb"),
        Hold(start, 0.0, 3.0, label="Settle"),
        circle,
        Hold(end, 0.0, 4.0, label="Hover"),
    ]), circle


def run(show=False):
    print("\n=== Scenario 2: circle R = 2 m, 1 m altitude, 0.5 m/s ===")
    mission, circle = build_mission()
    x0 = np.zeros(12)
    x0[0] = R                     # drone starts on the ground under the circle start point
    res = simulate(mission, x0=x0)

    tc0, tc1 = phase_time(res, "Circle")
    # constant-speed part of the circle
    cs0, cs1 = tc0 + circle.tr, tc0 + circle.tr + circle.tc
    m = window(res, cs0, cs1)
    s, vw = res["state"], res["v_world"]
    rad_err = np.hypot(s[m, 0] - CENTER[0], s[m, 1] - CENTER[1]) - R
    spd = np.hypot(vw[m, 0], vw[m, 1])
    pos_err = np.linalg.norm(s[m, :3] - res["ref_pos"][m], axis=1)
    rows = [
        ("Goal 2: time at constant 0.5 m/s on the circle", f"{cs1 - cs0:.1f} s ({LAPS} laps)", cs1 - cs0 >= 60.0),
        ("Goal 2: mean speed on the circle", f"{spd.mean():.4f} m/s", abs(spd.mean() - SPEED) < 0.01),
        ("Goal 2: max radius error", f"{1000*np.abs(rad_err).max():.2f} mm", np.abs(rad_err).max() < 0.05),
        ("Goal 2: max altitude error", f"{1000*np.abs(s[m, 2] - ALT).max():.2f} mm", np.abs(s[m, 2] - ALT).max() < 0.05),
        ("Max 3-D tracking error (position vs. command)", f"{1000*pos_err.max():.2f} mm", None),
        ("Bank angle needed (v^2/(gR))", f"{np.rad2deg(np.arctan(SPEED**2/(9.81*R))):.2f} deg", None),
    ] + common_checks(res)
    print_table("Scenario 2 results", rows)

    title = "Scenario 2 - circle"
    paths = [plot.fig_circle(res, CENTER, R, tc0, tc1, OUT),
             plot.fig_com(res, title, OUT),
             plot.fig_euler(res, title, OUT),
             plot.fig_propulsion(res, title, OUT),
             export_csv(res, OUT)]
    print("Saved:\n  " + "\n  ".join(paths))
    plot.finish(show)
    return res


if __name__ == "__main__":
    run(show="--show" in sys.argv)
