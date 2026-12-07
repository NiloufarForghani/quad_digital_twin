"""
plotting.py - Figures for the three performance-goal scenarios.

Convention in every figure: simulated response = solid coloured line,
command / reference = dashed grey line.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: F401  (registers 3-D projection)

# ---- palette (validated categorical order) and neutral inks ----
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # blue, orange, aqua, yellow
REF = "#6b6b6b"          # command / reference
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
LIMIT = "#ec4647"         
BAND = "#f4f4f4"


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
"font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
"mathtext.fontset": "stix",      # Times-style math for $\phi$, $\theta$, $\psi$
"axes.unicode_minus": True,
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.spines.top": True, "axes.spines.right": True,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 9,
        "figure.titlesize": 13, "figure.titleweight": "bold",
    })


setup_style()


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path)
    return path


def finish(show):
    """Show all open figures (interactive windows in VS Code) or just close them."""
    if show:
        plt.savefig(dpi=300, bbox_inches="tight")
        plt.show()
    plt.close("all")


def shade_phases(ax, res, label=False, min_label_width=2.5, t_max=None):
    """Light alternating bands for mission phases (optionally labelled at the top)."""
    t_max = res["t"][-1] if t_max is None else t_max
    last_center = -np.inf
    min_gap = 0.075 * t_max                      # keep labels from overlapping
    for i, (name, t0, t1) in enumerate(res["phases"]):
        if t0 >= t_max:
            break
        t1 = min(t1, t_max)
        if i % 2 == 1:
            ax.axvspan(t0, t1, color=BAND, zorder=0, lw=0)
        center = (t0 + t1) / 2
        if label and (t1 - t0) >= min_label_width and center - last_center >= min_gap:
            ax.text(center, 1.01, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=MUTED)
            last_center = center


def _limit_time(axs, t_max):
    if t_max is not None:
        for ax in np.atleast_1d(axs).ravel():
            ax.set_xlim(-0.5, t_max)


def _min_span(ax, y, span):
    """Avoid magnifying numerical noise: show at least `span` on the y-axis."""
    lo, hi = np.nanmin(y), np.nanmax(y)
    if hi - lo < span:
        mid = 0.5 * (hi + lo)
        ax.set_ylim(mid - span / 2, mid + span / 2)


# --------------------------------------------------------------------------
# Common figures
# --------------------------------------------------------------------------
def fig_com(res, title, out_dir, name="com_position.png", phases=True, t_max=None):
    t, s, r = res["t"], res["state"], res["ref_pos"]
    if t_max is not None:
        k = t <= t_max
        t, s, r = t[k], s[k], r[k]
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for i, (ax, lab) in enumerate(zip(axs, ["x", "y", "z (altitude)"])):
        if phases:
            shade_phases(ax, res, label=(i == 0), t_max=t_max)
        ax.plot(t, r[:, i], "--", color=REF, lw=1.6, label="command")
        ax.plot(t, s[:, i], color=C[0], label="simulated")
        ax.set_ylabel(f"{lab} [m]")
        _min_span(ax, np.r_[s[:, i], r[:, i]], 0.2)
    _limit_time(axs, t_max)
    axs[0].legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.22))
    axs[-1].set_xlabel("time [s]")
    fig.suptitle(f"{title} - centre-of-mass position", y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, name)


def fig_euler(res, title, out_dir, name="euler_angles.png", phases=True, t_max=None):
    k = np.ones(len(res["t"]), bool) if t_max is None else res["t"] <= t_max
    t, s = res["t"][k], res["state"][k]
    psi, theta, phi = (np.rad2deg(np.unwrap(s[:, 3])), np.rad2deg(s[:, 4]), np.rad2deg(s[:, 5]))
    cmds = [np.rad2deg(res["phi_cmd"][k]), np.rad2deg(res["theta_cmd"][k]), np.rad2deg(np.unwrap(res["psi_cmd"][k]))]
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for i, (ax, y, yc, lab) in enumerate(zip(axs, [phi, theta, psi], cmds,
                                               ["roll  φ", "pitch  θ", "yaw  ψ"])):
        if phases:
            shade_phases(ax, res, label=(i == 0), t_max=t_max)
        ax.plot(t, yc, "--", color=REF, lw=1.6, label="command")
        ax.plot(t, y, color=C[0], label="simulated")
        ax.set_ylabel(f"{lab} [deg]")
        _min_span(ax, np.r_[y, yc], 2.0)
    _limit_time(axs, t_max)
    axs[0].legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.22))
    axs[-1].set_xlabel("time [s]")
    fig.suptitle(f"{title} - Euler angles (z-y-x)", y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, name)


def fig_propulsion(res, title, out_dir, name="propulsion_battery.png"):
    """Small multiples: rotor speeds, battery voltage, battery current, state of charge."""
    t = res["t"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    ax = axs[0, 0]
    rpm = res["omega"] * 60 / (2 * np.pi)
    for i in range(4):
        ax.plot(t, rpm[:, i], color=C[i], lw=1.4, label=f"rotor {i+1}")
    ax.set_title("Rotor speeds", loc="left")
    ax.set_ylabel("[RPM]")
    ax.legend(ncol=4, loc="lower center", fontsize=8)
    ax = axs[0, 1]
    ax.plot(t, res["V_batt"], color=C[0])
    ax.axhline(4 * 3.3, color=LIMIT, lw=1, ls=":")
    ax.text(t[-1], 4 * 3.3, " cut-off 13.2 V", color=LIMIT, va="bottom", ha="right", fontsize=8)
    ax.set_title("Battery voltage", loc="left")
    ax.set_ylabel("[V]")
    ax = axs[1, 0]
    ax.plot(t, res["I_batt"], color=C[0])
    ax.set_title("Battery current", loc="left")
    ax.set_ylabel("[A]")
    ax.set_xlabel("time [s]")
    ax = axs[1, 1]
    ax.plot(t, 100 * res["soc"], color=C[0])
    ax.set_title("State of charge", loc="left")
    ax.set_ylabel("[%]")
    ax.set_ylim(0, 105)
    ax.set_xlabel("time [s]")
    ax.text(t[-1], 100 * res["soc"][-1] - 8, f"{100*res['soc'][-1]:.1f} % left\n"
            f"{res['energy_Wh'][-1]:.1f} Wh used", ha="right", va="top", fontsize=9)
    fig.suptitle(f"{title} - propulsion & battery (ER2, ER3)")
    fig.tight_layout()
    return _save(fig, out_dir, name)


# --------------------------------------------------------------------------
# Scenario 1 - hover
# --------------------------------------------------------------------------
def fig_hover_detail(res, t0, t1, out_dir, name="hover_detail.png"):
    t, s = res["t"], res["state"]
    m = (t >= t0) & (t <= t1)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axs[0]
    ax.plot(t[m] - t0, 100 * (s[m, 2] - 1.0), color=C[0])
    ax.axhline(0, color=REF, ls="--", lw=1.4)
    ax.set_title("Altitude error during the 2-minute hover", loc="left")
    ax.set_xlabel("time since hover start [s]")
    ax.set_ylabel("z - 1 m  [cm]")
    ax = axs[1]
    total = res["thrust"][m].sum(axis=1)
    ax.plot(t[m] - t0, total, color=C[0], label="total rotor thrust (4 rotors)")
    ax.axhline(res["mass"] * 9.81, color=REF, ls="--", lw=1.4, label=f"weight  m g = {res['mass']*9.81:.2f} N")
    _min_span(ax, total, 0.5)
    ax.set_title("Lift balances gravity", loc="left")
    ax.set_xlabel("time since hover start [s]")
    ax.set_ylabel("[N]")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, out_dir, name)


# --------------------------------------------------------------------------
# Scenario 2 - circle
# --------------------------------------------------------------------------
def fig_circle(res, center, radius, t_circ0, t_circ1, out_dir, name="circle_topview.png"):
    t, s, vw = res["t"], res["state"], res["v_world"]
    m = (t >= t_circ0) & (t <= t_circ1)
    fig = plt.figure(figsize=(13, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1])

    ax = fig.add_subplot(gs[:, 0])
    th = np.linspace(0, 2 * np.pi, 721)
    ax.plot(center[0] + radius * np.cos(th), center[1] + radius * np.sin(th), "--", color=REF, lw=1.6,
            label=f"ideal circle, R = {radius:.1f} m")
    ax.plot(s[:, 0], s[:, 1], color=C[0], lw=2.0, label="simulated CoM path")
    ax.plot(s[0, 0], s[0, 1], "o", color=C[1], ms=8, label="take-off point")
    ax.plot(*center[:2], "+", color=REF, ms=12, mew=1.4)
    ax.set_aspect("equal")
    pad = 0.6
    ax.set_xlim(center[0] - radius - pad, center[0] + radius + pad)
    ax.set_ylim(center[1] - radius - pad, center[1] + radius + pad)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Top view at 1 m altitude", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)

    rad = np.hypot(s[:, 0] - center[0], s[:, 1] - center[1])
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(t[m], 1000 * (rad[m] - radius), color=C[0])
    ax.axhline(0, color=REF, ls="--", lw=1.4)
    ax.set_title("Radius error  |r| - R", loc="left")
    ax.set_ylabel("[mm]")

    ax = fig.add_subplot(gs[1, 1], sharex=fig.axes[1])
    ax.plot(t[m], np.hypot(res["ref_vel"][m, 0], res["ref_vel"][m, 1]), "--", color=REF, lw=1.6, label="command")
    ax.plot(t[m], np.hypot(vw[m, 0], vw[m, 1]), color=C[0], label="simulated")
    ax.set_title("Horizontal speed", loc="left")
    ax.set_ylabel("[m/s]")
    ax.set_xlabel("time [s]")
    ax.set_ylim(0, 0.65)
    ax.legend(loc="lower center", ncol=2)
    fig.suptitle("Scenario 2 - circle, R = 2 m, 1 m altitude, 0.5 m/s")
    fig.tight_layout()
    return _save(fig, out_dir, name)


# --------------------------------------------------------------------------
# Scenario 3 - multi-phase mission
# --------------------------------------------------------------------------
def _heading_samples(res, spacing=1.0, n_yaw=4):
    """Indices for heading arrows: every `spacing` metres of horizontal travel, plus a fan
    of arrows wherever the drone yaws in place."""
    s = res["state"]
    path = np.r_[0.0, np.cumsum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])))]
    idx = [int(np.searchsorted(path, d)) for d in np.arange(0.0, path[-1] + 1e-9, spacing)]
    for name, t0, t1 in res["phases"]:
        if name.lower().startswith("yaw"):
            idx += list(np.searchsorted(res["t"], np.linspace(t0, t1, n_yaw)))
    return sorted(set(min(i, len(s) - 1) for i in idx))


def fig_mission_3d(res, waypoints, out_dir, name="mission_3d.png"):
    s = res["state"]
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(res["ref_pos"][:, 0], res["ref_pos"][:, 1], res["ref_pos"][:, 2], "--", color=REF, lw=1.4,
            label="commanded path")
    ax.plot(s[:, 0], s[:, 1], s[:, 2], color=C[0], lw=2.2, label="simulated CoM path")
    ax.plot(s[:, 0], s[:, 1], 0 * s[:, 2], color=AXIS, lw=1.0, label="ground track")
    # heading arrows (body x-axis)
    for k in _heading_samples(res, spacing=1.0):
        psi = s[k, 3]
        ax.quiver(s[k, 0], s[k, 1], s[k, 2], np.cos(psi), np.sin(psi), 0, length=0.45,
                  color=C[1], linewidth=1.6, arrow_length_ratio=0.35)
    ax.plot([], [], color=C[1], lw=1.6, label="heading (body x-axis)")
    for lab, p in waypoints:
        ax.scatter(*p, color=INK, s=22, depthshade=False)
        ax.text(p[0], p[1], p[2] + 0.12, lab, fontsize=9, color=INK)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-0.5, 5.5)
    ax.set_zlim(0, 1.5)
    ax.set_box_aspect((6, 6, 2.2))
    ax.view_init(elev=24, azim=-128)
    ax.legend(loc="upper left")
    ax.set_title("Scenario 3 - multi-phase mission (3-D view)", fontweight="bold")
    return _save(fig, out_dir, name)


def fig_mission_detail(res, out_dir, name="mission_detail.png", t_flight=None):
    t, s, vw = res["t"], res["state"], res["v_world"]
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5])

    ax = fig.add_subplot(gs[:, 0])
    ax.plot(res["ref_pos"][:, 0], res["ref_pos"][:, 1], "--", color=REF, lw=1.4, label="command")
    ax.plot(s[:, 0], s[:, 1], color=C[0], label="simulated")
    for k in _heading_samples(res, spacing=1.25):
        psi = s[k, 3]
        ax.annotate("", xy=(s[k, 0] + 0.35 * np.cos(psi), s[k, 1] + 0.35 * np.sin(psi)),
                    xytext=(s[k, 0], s[k, 1]),
                    arrowprops=dict(arrowstyle="-|>", color=C[1], lw=1.4))
    ax.plot([], [], color=C[1], lw=1.4, label="heading")
    ax.set_aspect("equal")
    ax.set_xlim(-0.7, 5.7)
    ax.set_ylim(-0.7, 5.7)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Top view", loc="left")
    ax.legend(loc="upper left")

    ax = fig.add_subplot(gs[0, 1])
    tf = t[-1] if t_flight is None else t_flight
    k = t <= tf
    shade_phases(ax, res, label=True, t_max=tf, min_label_width=1.5)
    ax.plot(t[k], np.hypot(res["ref_vel"][k, 0], res["ref_vel"][k, 1]), "--", color=REF, lw=1.4, label="command")
    ax.plot(t[k], np.hypot(vw[k, 0], vw[k, 1]), color=C[0], label="simulated")
    ax.set_xlim(-0.5, tf)
    ax.set_ylabel("horizontal speed [m/s]")
    ax.set_xlabel("time [s]  (flight phases before landing)")
    ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[1, 1])
    shade_phases(ax, res)
    ax.plot(t, 100 * res["ref_vel"][:, 2], "--", color=REF, lw=1.4, label="command")
    ax.plot(t, 100 * vw[:, 2], color=C[0], label="simulated")
    ax.axhline(-1.0, color=LIMIT, ls=":", lw=1.2)
    ax.text(0.55 * t[-1], -1.08, "landing limit  -1 cm/s", color=LIMIT, fontsize=8, va="top")
    ax.set_ylim(-3.0, 3.0)
    ax.set_ylabel("vertical speed [cm/s]")
    ax.set_xlabel("time [s]")
    ax.set_title("Vertical speed (zoomed to ±3 cm/s; climb exceeds the scale)", loc="left", fontsize=9,
                 fontweight="normal", color=MUTED)
    fig.suptitle("Scenario 3 - path, heading and speeds")
    fig.tight_layout()
    return _save(fig, out_dir, name)
