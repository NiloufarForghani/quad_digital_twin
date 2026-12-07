"""
dynamics.py - 6-DOF rigid-body equations of motion (report Sections 2.2-2.5, lecture 'step_6dof').

State vector (12), in the order of the report's final equations of motion (Sec. 2.5):

    x = [ q (x, y, z) | Theta (psi, theta, phi) | v_B (u, v, w) | omega_B (p, q, r) ]
          world pos.    yaw, pitch, roll          body velocity   body angular rate

    q_dot      = R_body_in_world @ v_B                                         (eq. 12)
    Theta_dot  = [ (Ry Rx)^T e_z , Rx^T e_y , e_x ]^-1 @ omega_B               (eq. 17)
    v_B_dot    = f_body / m - omega_B x v_B                                    (eq. 21)
                 f_body = R^T [0, 0, -m g] + [0, 0, sum(F_i)]                 (eq. 20)
    omega_B_dot = I^-1 ( tau_B - omega_B x (I omega_B) )                      (eq. 24)
                 tau_B  = sum( r_i x [0,0,F_i] ) + [0, 0, -sum(dir_i * Mz_i)]   (rotor forces/torques)

Gravity and the 4 rotor lifts are the only external loads (ER1).
"""

import numpy as np
from . import parameters as P
from .rotations import rot_body_to_world, euler_rates

# Named state indices
X, Y, Z, PSI, THETA, PHI, U, V, W, PP, QQ, RR = range(12)
POS = slice(0, 3)
EUL = slice(3, 6)
VEL = slice(6, 9)
OMG = slice(9, 12)


def body_wrench(thrusts, torques):
    """Net body-frame force [0,0,F] and torque tau_B from the 4 rotors."""
    f_total = np.sum(thrusts)
    tau_x = np.sum(P.ROTOR_POS[:, 1] * thrusts)               # roll  : y_i * F_i
    tau_y = np.sum(-P.ROTOR_POS[:, 0] * thrusts)              # pitch : -x_i * F_i
    tau_z = np.sum(-P.ROTOR_DIR * torques)                    # yaw   : reaction torque of the rotors
    return np.array([0.0, 0.0, f_total]), np.array([tau_x, tau_y, tau_z])


def state_derivative(state, thrusts, torques):
    """dynamics_6dof: returns d(state)/dt for given rotor thrusts and torques (held constant over a step)."""
    psi, theta, phi = state[EUL]
    v_b = state[VEL]
    w_b = state[OMG]

    R = rot_body_to_world(psi, theta, phi)
    f_rotor, tau_b = body_wrench(thrusts, torques)

    q_dot = R @ v_b                                                     # eq. 12
    eul_dot = euler_rates(theta, phi, w_b)                              # eq. 17

    f_body = R.T @ np.array([0.0, 0.0, -P.MASS * P.G]) + f_rotor        # eq. 20
    f_body -= P.FUSELAGE_DRAG * v_b                                     # optional (0 by default)
    v_dot = f_body / P.MASS - np.cross(w_b, v_b)                        # eq. 21

    w_dot = P.INERTIA_INV @ (tau_b - np.cross(w_b, P.INERTIA @ w_b))    # eq. 24

    return np.concatenate([q_dot, eul_dot, v_dot, w_dot])


def rk4_step(state, thrusts, torques, dt):
    """step_6dof: 4th-order Runge-Kutta (the 'gold standard' option on slide 12)."""
    k1 = state_derivative(state, thrusts, torques)
    k2 = state_derivative(state + 0.5 * dt * k1, thrusts, torques)
    k3 = state_derivative(state + 0.5 * dt * k2, thrusts, torques)
    k4 = state_derivative(state + dt * k3, thrusts, torques)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def euler_step(state, thrusts, torques, dt):
    """Forward Euler alternative (1st order) - kept for comparison."""
    return state + dt * state_derivative(state, thrusts, torques)


def world_velocity(state):
    """Earth-frame velocity of the CoM, R @ v_B."""
    return rot_body_to_world(*state[EUL]) @ state[VEL]
