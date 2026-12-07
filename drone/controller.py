"""
controller.py - Flight control computer (lecture slides 'Inner Controller Loop' and 'Pilot Module').

Outer loop (waypoint_controller, mission mode):
    a_x = a_x,ff + Kp_xy (x_ref - x) + Kd_xy (v_x,ref - v_x)       (same for y)
    small-angle tilt:   [a_x, a_y]^T = g * Rz2(psi) [theta, -phi]^T  -> theta_cmd, phi_cmd  (clipped to 25 deg)

Inner loop (flight_controller):
    a_z,cmd     = a_z,ff + Kp_alt (z_ref - z) + Kd_alt (v_z,ref - v_z) + Ki_alt * integral(e_z)
    T_body,z    = m (g + a_z,cmd) / (cos(phi) cos(theta))
    p_dot_cmd   = Kp_att (phi_cmd - phi) - Kd_att p          ->  tau_x = Ixx * p_dot_cmd
    q_dot_cmd   = Kp_att (theta_cmd - theta) - Kd_att q      ->  tau_y = Iyy * q_dot_cmd
    r_dot_cmd   = Kp_yaw wrap(psi_cmd - psi) + Kd_yaw (psi_dot,ref - r) -> tau_z = Izz * r_dot_cmd

allocation_matrix:
    T_cmd = B @ T_prop ;  B = [ 1 1 1 1 ;  y_i ;  -x_i ;  -dir_i * C_PT ]
    T_prop -> Omega_prop (constant C_T) -> Mz_prop (constant C_P) -> throttle delta (motor-ESC inverse)

The integral term on altitude is an addition to the slide's PD law: it removes the steady
offset caused by the controller's constant-C_T model vs. the plant's full BEMT model.
"""

import numpy as np
from . import parameters as P
from .propeller import K_THRUST, K_TORQUE, TORQUE_TO_THRUST
from .motor_esc import throttle_for
from .rotations import rot_body_to_world, wrap_angle
from .dynamics import POS, EUL, VEL, OMG


def _gains(wn, zeta):
    return wn ** 2, 2.0 * zeta * wn


class FlightController:
    MAX_TILT = np.deg2rad(25.0)

    def __init__(self, dt):
        self.dt = dt
        # Natural frequency / damping design (outer loops >= 4x slower than inner loops)
        self.kp_xy, self.kd_xy = _gains(2.0, 1.0)
        self.kp_alt, self.kd_alt = _gains(2.5, 0.9)
        self.ki_alt = 1.5
        self.kp_att, self.kd_att = _gains(12.0, 1.0)
        self.kp_yaw, self.kd_yaw = _gains(3.0, 0.9)
        self.int_z = 0.0

        # Mixer matrix B (slide 16)
        self.B = np.vstack([np.ones(P.N_ROTORS),
                            P.ROTOR_POS[:, 1],
                            -P.ROTOR_POS[:, 0],
                            -P.ROTOR_DIR * TORQUE_TO_THRUST])
        self.B_inv = np.linalg.inv(self.B)

        # Max rotor thrust: limited by the 20 A ESC current (motor torque = Kt * I)
        q_max = P.K_T * P.ESC_MAX_CURRENT
        omega_max = np.sqrt(q_max / K_TORQUE)
        self.T_max = K_THRUST * omega_max ** 2
        self.T_min = 0.0

    def reset(self):
        self.int_z = 0.0

    def update(self, state, ref, v_batt, airborne_allowed=True):
        """Returns (throttles[4], info dict with commanded angles/forces)."""
        pos = state[POS]
        psi, theta, phi = state[EUL]
        p, q, r = state[OMG]
        v_w = rot_body_to_world(psi, theta, phi) @ state[VEL]

        # ---------------- outer loop: position -> tilt commands ----------------
        ax = ref.acc[0] + self.kp_xy * (ref.pos[0] - pos[0]) + self.kd_xy * (ref.vel[0] - v_w[0])
        ay = ref.acc[1] + self.kp_xy * (ref.pos[1] - pos[1]) + self.kd_xy * (ref.vel[1] - v_w[1])
        c, s = np.cos(psi), np.sin(psi)
        theta_cmd = (c * ax + s * ay) / P.G
        phi_cmd = (s * ax - c * ay) / P.G
        theta_cmd = np.clip(theta_cmd, -self.MAX_TILT, self.MAX_TILT)
        phi_cmd = np.clip(phi_cmd, -self.MAX_TILT, self.MAX_TILT)
        psi_cmd = ref.yaw

        # ---------------- altitude -> collective thrust ----------------
        e_z = ref.pos[2] - pos[2]
        if airborne_allowed:
            self.int_z = np.clip(self.int_z + e_z * self.dt, -0.5, 0.5)
        az = ref.acc[2] + self.kp_alt * e_z + self.kd_alt * (ref.vel[2] - v_w[2]) + self.ki_alt * self.int_z
        tilt = max(np.cos(phi) * np.cos(theta), 0.5)
        T_z = P.MASS * (P.G + az) / tilt

        # ---------------- attitude -> body torques ----------------
        p_dot = self.kp_att * (phi_cmd - phi) - self.kd_att * p
        q_dot = self.kp_att * (theta_cmd - theta) - self.kd_att * q
        r_dot = self.kp_yaw * wrap_angle(psi_cmd - psi) + self.kd_yaw * (ref.yaw_rate - r)
        tau = P.INERTIA @ np.array([p_dot, q_dot, r_dot])

        # ---------------- allocation: T_cmd -> T_prop -> Omega -> Mz -> throttle ----------------
        T_cmd = np.array([T_z, tau[0], tau[1], tau[2]])
        T_prop = np.clip(self.B_inv @ T_cmd, self.T_min, self.T_max)
        omega_cmd = np.sqrt(T_prop / K_THRUST)
        mz_cmd = K_TORQUE * omega_cmd ** 2
        delta = throttle_for(omega_cmd, mz_cmd, v_batt)
        # Do not spin props hard while commanded to stay on the ground
        if not airborne_allowed:
            delta = np.full(P.N_ROTORS, throttle_for(np.array([150.0]), np.array([0.0]), v_batt)[0])

        info = {"phi_cmd": phi_cmd, "theta_cmd": theta_cmd, "psi_cmd": psi_cmd,
                "T_cmd": T_z, "T_prop": T_prop}
        return delta, info
