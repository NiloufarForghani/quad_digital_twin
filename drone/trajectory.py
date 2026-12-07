"""
trajectory.py - Mission definition / mission scheduler (lecture 'Pilot Module').

A mission is a list of segments. At every time step the scheduler finds the active
segment and returns a reference (position, velocity, acceleration, yaw, yaw rate).
Smooth (minimum-jerk, quintic) profiles are used so that the commanded motion is
physically flyable - no step inputs.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Ref:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    yaw: float
    yaw_rate: float
    phase: str
    on_ground: bool = False     # True -> stay on the ground, motors idling
    landing: bool = False       # True -> disarm at touchdown


# ---- quintic minimum-jerk shape function s(tau), tau in [0, 1] ----
def _mj(tau):
    tau = np.clip(tau, 0.0, 1.0)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
    dds = 60 * tau - 180 * tau ** 2 + 120 * tau ** 3
    return s, ds, dds


def _mj_integral(tau):
    """Integral of s(tau) from 0 to tau (used for smooth speed ramps)."""
    tau = np.clip(tau, 0.0, 1.0)
    return 2.5 * tau ** 4 - 3 * tau ** 5 + tau ** 6


class Segment:
    duration = 0.0
    label = ""

    def sample(self, t):
        raise NotImplementedError


class Idle(Segment):
    """Sit on the ground, armed, motors idling."""
    def __init__(self, pos, yaw, duration, label="Idle on ground"):
        self.p, self.yaw, self.duration, self.label = np.asarray(pos, float), yaw, duration, label

    def sample(self, t):
        z = np.zeros(3)
        return Ref(self.p.copy(), z, z.copy(), self.yaw, 0.0, self.label, on_ground=True)


class Hold(Segment):
    def __init__(self, pos, yaw, duration, label="Hover"):
        self.p, self.yaw, self.duration, self.label = np.asarray(pos, float), yaw, duration, label

    def sample(self, t):
        z = np.zeros(3)
        return Ref(self.p.copy(), z, z.copy(), self.yaw, 0.0, self.label)


class Line(Segment):
    """Straight line p0 -> p1 with a minimum-jerk profile (rest-to-rest)."""
    def __init__(self, p0, p1, yaw, duration, label="Line"):
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        self.yaw, self.duration, self.label = yaw, duration, label

    def sample(self, t):
        T = self.duration
        s, ds, dds = _mj(t / T)
        d = self.p1 - self.p0
        return Ref(self.p0 + s * d, ds / T * d, dds / T ** 2 * d, self.yaw, 0.0, self.label)


class Yaw(Segment):
    """Rotate in place from yaw0 to yaw1 (minimum-jerk)."""
    def __init__(self, pos, yaw0, yaw1, duration, label="Yaw"):
        self.p, self.y0, self.y1 = np.asarray(pos, float), yaw0, yaw1
        self.duration, self.label = duration, label

    def sample(self, t):
        T = self.duration
        s, ds, _ = _mj(t / T)
        z = np.zeros(3)
        return Ref(self.p.copy(), z, z.copy(), self.y0 + s * (self.y1 - self.y0),
                   ds / T * (self.y1 - self.y0), self.label)


class Circle(Segment):
    """
    Horizontal circle (counter-clockwise seen from above) starting at angle 0.
    Speed ramps smoothly 0 -> V over t_ramp, stays at V for t_cruise, ramps back to 0.
    The position always lies exactly on the circle; feed-forward includes the
    centripetal acceleration V^2/R.
    """
    def __init__(self, center, radius, speed, t_cruise, t_ramp=4.0, yaw=0.0, label="Circle"):
        self.c, self.R, self.V = np.asarray(center, float), radius, speed
        self.tc, self.tr, self.yaw, self.label = t_cruise, t_ramp, yaw, label
        self.duration = t_cruise + 2 * t_ramp

    def _arc(self, t):
        """Arc length, speed and tangential acceleration at time t."""
        V, tr, tc = self.V, self.tr, self.tc
        if t < tr:
            tau = t / tr
            s, ds, _ = _mj(tau)
            return V * tr * _mj_integral(tau), V * s, V * ds / tr
        if t < tr + tc:
            return V * tr * 0.5 + V * (t - tr), V, 0.0
        tau = (t - tr - tc) / tr
        s, ds, _ = _mj(tau)
        return V * tr * 0.5 + V * tc + V * tr * (tau - _mj_integral(tau)), V * (1 - s), -V * ds / tr

    def sample(self, t):
        arc, v, a_t = self._arc(t)
        ang = arc / self.R
        er = np.array([np.cos(ang), np.sin(ang), 0.0])       # radial unit vector
        et = np.array([-np.sin(ang), np.cos(ang), 0.0])      # tangential unit vector
        pos = self.c + self.R * er
        vel = v * et
        acc = a_t * et - (v ** 2 / self.R) * er
        return Ref(pos, vel, acc, self.yaw, 0.0, self.label)


class Descend(Segment):
    """
    Vertical descent at a constant rate (smooth start) until below the ground.
    The simulator disarms the motors at touchdown.
    """
    def __init__(self, pos_start, rate, t_ramp=3.0, yaw=0.0, label="Land", z_end=-0.05):
        self.p0, self.rate, self.tr, self.yaw, self.label = np.asarray(pos_start, float), rate, t_ramp, yaw, label
        dist = self.p0[2] - z_end
        self.duration = dist / rate + t_ramp / 2.0 + 30.0      # generous: ends at touchdown anyway

    def sample(self, t):
        tr = self.tr
        if t < tr:
            tau = t / tr
            s, ds, _ = _mj(tau)
            dz, vz, az = self.rate * tr * _mj_integral(tau), self.rate * s, self.rate * ds / tr
        else:
            dz, vz, az = self.rate * tr * 0.5 + self.rate * (t - tr), self.rate, 0.0
        pos = self.p0 - np.array([0.0, 0.0, dz])
        return Ref(pos, np.array([0.0, 0.0, -vz]), np.array([0.0, 0.0, -az]), self.yaw, 0.0,
                   self.label, landing=True)


class Mission:
    """Mission scheduler: picks the active segment for the current time."""

    def __init__(self, segments):
        self.segments = segments
        self.t_start = np.cumsum([0.0] + [s.duration for s in segments[:-1]])
        self.duration = float(sum(s.duration for s in segments))

    def phase_bounds(self):
        return [(s.label, t0, t0 + s.duration) for s, t0 in zip(self.segments, self.t_start)]

    def sample(self, t):
        idx = int(np.searchsorted(self.t_start, t, side="right") - 1)
        idx = min(max(idx, 0), len(self.segments) - 1)
        seg = self.segments[idx]
        return seg.sample(min(t - self.t_start[idx], seg.duration)), idx
