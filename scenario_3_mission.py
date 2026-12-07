"""
Scenario 3 - Performance goal 3: multi-phase flight.

    1. Launch from the ground and climb vertically to 1 m
    2. Fly a straight line of 5 m at 1 m altitude, average speed 1 m/s (5 s)
    3. Stop (hover)
    4. Yaw 90 deg to the left (counter-clockwise seen from above)
    5. Fly another 5 m straight line in the new heading direction
    6. Stop (hover)
    7. Land vertically, never faster than 1 cm/s (commanded 0.8 cm/s)

Run:   python scenario_3_mission.py [--show]
"""

import os
import sys
import numpy as np

from drone.trajectory import Mission, Idle, Line, Hold, Yaw, Descend
from drone.simulator import simulate
from drone import plotting as plot
from drone.analysis import common_checks, print_table, export_csv, window, phase_time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "scenario_3_mission")
ALT = 1.0
LEG = 5.0
LEG_SPEED = 1.0                 # average speed [m/s] -> leg duration 5 s
LAND_RATE = 0.008               # commanded descent rate [m/s] (limit is 0.01 m/s)

P0 = np.array([0.0, 0.0, 0.0])
A = np.array([0.0, 0.0, ALT])           # top of climb
B = np.array([LEG, 0.0, ALT])           # end of leg 1 (heading +x)
Cp = np.array([LEG, LEG, ALT])          # end of leg 2 (heading +y after the left yaw)
YAW1, YAW2 = 0.0, np.deg2rad(90.0)


def build_mission():
    t_leg = LEG / LEG_SPEED
    return Mission([
        Idle(P0, YAW1, 1.0, label="Idle"),
        Line(P0, A, YAW1, 5.0, label="Climb"),
        Hold(A, YAW1, 3.0, label="Hover"),
        Line(A, B, YAW1, t_leg, label="Leg 1"),
        Hold(B, YAW1, 3.0, label="Stop"),
        Yaw(B, YAW1, YAW2, 4.0, label="Yaw 90°"),
        Hold(B, YAW2, 2.0, label="Hold"),
        Line(B, Cp, YAW2, t_leg, label="Leg 2"),
        Hold(Cp, YAW2, 3.0, label="Stop"),
        Descend(Cp, LAND_RATE, t_ramp=3.0, yaw=YAW2, label="Land at ≤ 1 cm/s"),
    ])


def leg_average_speed(res, label, p_end, tol=0.02, v_stop=0.05):
    """
    Average speed of a 5 m leg = horizontal distance flown / time from the commanded
    leg start until the drone has stopped at the end point
    (within `tol` of it horizontally and slower than `v_stop`).
    """
    t0, _ = phase_time(res, label)
    t, s, vw = res["t"], res["state"][:, :2], res["v_world"][:, :2]
    k0 = np.searchsorted(t, t0)
    ok = (t >= t0) & (np.linalg.norm(s - p_end[:2], axis=1) < tol) & (np.linalg.norm(vw, axis=1) < v_stop)
    k_stop = np.where(ok)[0][0]
    path = np.sum(np.linalg.norm(np.diff(s[k0:k_stop + 1], axis=0), axis=1))
    dt = t[k_stop] - t0
    return path / dt, dt, path


def run(show=False):
    print("\n=== Scenario 3: multi-phase mission ===")
    mission = build_mission()
    res = simulate(mission)
    s, vw, t = res["state"], res["v_world"], res["t"]

    v1, dt1, d1 = leg_average_speed(res, "Leg 1", B)
    v2, dt2, d2 = leg_average_speed(res, "Leg 2", Cp)
    ty0, ty1 = phase_time(res, "Yaw 90°")
    k_after_yaw = np.searchsorted(t, ty1 + 2.0)
    yaw_final = np.rad2deg(s[k_after_yaw, 3])
    tl0, _ = phase_time(res, "Land at ≤ 1 cm/s")
    ml = window(res, tl0, res["touchdown_t"])
    max_descent = -vw[ml, 2].min()
    climb_peak = s[window(res, *phase_time(res, "Climb")), 2].max()
    xy_err = np.linalg.norm(s[ml, :2] - Cp[:2], axis=1).max()

    rows = [
        ("Goal 3: climbed vertically to 1 m", f"z = {s[np.searchsorted(t, phase_time(res, 'Hover')[1]), 2]:.4f} m "
         f"(peak {climb_peak:.4f} m)", abs(s[np.searchsorted(t, phase_time(res, 'Hover')[1]), 2] - ALT) < 0.02),
        ("Goal 3: leg 1 average speed (5 m)", f"{v1:.3f} m/s ({d1:.3f} m in {dt1:.2f} s, start to stop)", abs(v1 - 1.0) < 0.1),
        ("Goal 3: yaw after 90 deg left turn", f"{yaw_final:.3f} deg", abs(yaw_final - 90.0) < 1.0),
        ("Goal 3: leg 2 average speed (5 m)", f"{v2:.3f} m/s ({d2:.3f} m in {dt2:.2f} s, start to stop)", abs(v2 - 1.0) < 0.1),
        ("Goal 3: max descent speed while landing", f"{100*max_descent:.3f} cm/s", max_descent <= 0.01),
        ("Goal 3: touchdown vertical speed", f"{-100*res['touchdown_vz']:.3f} cm/s", -res["touchdown_vz"] <= 0.01),
        ("Goal 3: horizontal drift during landing", f"{1000*xy_err:.2f} mm", None),
        ("Mission time to touchdown", f"{res['touchdown_t']:.1f} s", None),
        ("Max tilt angle in flight", f"{np.rad2deg(np.abs(s[:, 4:6]).max()):.2f} deg", None),
    ] + common_checks(res)
    print_table("Scenario 3 results", rows)

    title = "Scenario 3 - multi-phase mission"
    waypoints = [("start", P0), ("A (1 m)", A), ("B", B), ("C", Cp), ("landing", np.array([Cp[0], Cp[1], 0.0]))]
    t_flight = phase_time(res, "Land at \u2264 1 cm/s")[0] + 5.0     # end of flight phases (+5 s)
    paths = [plot.fig_mission_3d(res, waypoints, OUT),
             plot.fig_mission_detail(res, OUT, t_flight=t_flight),
             plot.fig_com(res, title, OUT),
             plot.fig_euler(res, title, OUT),
             plot.fig_com(res, title + " (flight phases)", OUT, name="com_position_flight_zoom.png", t_max=t_flight),
             plot.fig_euler(res, title + " (flight phases)", OUT, name="euler_angles_flight_zoom.png", t_max=t_flight),
             plot.fig_propulsion(res, title, OUT),
             export_csv(res, OUT)]
    print("Saved:\n  " + "\n  ".join(paths))
    plot.finish(show)
    return res


if __name__ == "__main__":
    run(show="--show" in sys.argv)
