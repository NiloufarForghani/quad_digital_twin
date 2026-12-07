"""
motor_esc.py - Motor + ESC module (lecture slide 'Motor-ESC Module').

Inputs : throttle delta (x4, 0..1), V_batt, Omega_now (x4), propeller torque Mz (x4), armed
Outputs: Omega_next (x4), battery current I_batt

    Kt = Ke = 1/Kv                                   (Kv in rad/s/V)
    M_friction = Kt * I_idle * tanh(Omega / 5 rad/s)
    V_motor    = delta * V_batt
    Steady-state speed from torque + voltage balance:
        Kt * I = Mz_prop + M_friction ,  I * R = V_motor - Ke * Omega
    First-order spool-up with tau = I_rotor * R / (Kt * Ke):
        Omega_next = Omega_now * exp(-dt/tau) + Omega_ss * (1 - exp(-dt/tau))
    Battery current from power balance:
        V_batt * I_batt = delta * V_batt * I_motor / eta_ESC

This is the ONLY way the simulated drone can change its state (ER2): the controller
sets 4 throttles -> 4 motor torques -> 4 rotor speeds -> 4 thrusts/torques.
"""

import numpy as np
from . import parameters as P

TAU_MOTOR = P.I_ROTOR * P.MOTOR_R / (P.K_T * P.K_E)       # [s] mechanical time constant


def friction_torque(omega):
    return P.K_T * P.MOTOR_I_IDLE * np.tanh(omega / 5.0)


def motor_esc_step(delta, v_batt, omega_now, mz_prop, armed, dt):
    """Vectorised over the 4 motors. Returns (omega_next, i_batt, i_motor, motor_torque)."""
    delta = np.clip(delta, 0.0, 1.0) * (1.0 if armed else 0.0)
    v_motor = delta * v_batt

    # Motor current from voltage balance at the current speed (ESC current limit applied)
    i_motor = (v_motor - P.K_E * omega_now) / P.MOTOR_R
    i_motor = np.clip(i_motor, 0.0, P.ESC_MAX_CURRENT)
    motor_torque = P.K_T * i_motor

    # Steady-state speed for the present load torque
    i_ss = (mz_prop + friction_torque(omega_now)) / P.K_T
    omega_ss = (v_motor - i_ss * P.MOTOR_R) / P.K_E
    omega_ss = np.maximum(omega_ss, 0.0)

    a = np.exp(-dt / TAU_MOTOR)
    omega_next = omega_now * a + omega_ss * (1.0 - a)

    i_batt = np.sum(delta * i_motor) / P.ESC_EFFICIENCY
    return omega_next, i_batt, i_motor, motor_torque


def throttle_for(omega, mz_prop, v_batt):
    """
    Inverse model used by the flight controller (slide 17, step 3):
        I = (Mz_prop + M_friction)/Kt ;  delta * V_batt = I*R + Ke*Omega
    """
    i = (mz_prop + friction_torque(omega)) / P.K_T
    return np.clip((i * P.MOTOR_R + P.K_E * omega) / max(v_batt, 1e-3), 0.0, 1.0)
