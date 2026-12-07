"""
simulator.py - Quadcopter model loop (lecture slides 'Simulator Layout' and 'Quadcopter model').

Each time step:
    mission scheduler -> reference
    flight controller  -> 4 throttles             (only control input of the plant, ER2)
    propeller module   -> 4 thrusts + 4 torques   (BEMT, uses current rotor speed and body motion)
    motor-ESC module   -> next rotor speeds, battery current
    battery module     -> next battery voltage, state of charge, disarm flag
    6-DOF EOM (RK4)    -> next 12 states
    ground model       -> filtered states (no ground penetration)
"""

import numpy as np
from . import parameters as P
from .battery import Battery
from .controller import FlightController
from .dynamics import rk4_step, world_velocity, Z, EUL, VEL, OMG
from .ground import ground_filter
from .motor_esc import motor_esc_step
from .propeller import Propellers


def simulate(mission, x0=None, dt=0.004, t_end=None, verbose=True):
    """Run a mission. Returns a dict of time histories (numpy arrays)."""
    state = np.zeros(12) if x0 is None else np.asarray(x0, float).copy()
    t_end = mission.duration if t_end is None else t_end
    n = int(np.ceil(t_end / dt)) + 1

    ctrl = FlightController(dt)
    props = Propellers()
    batt = Battery()
    omega = np.zeros(P.N_ROTORS)
    armed = True
    landed = False
    touchdown_vz = np.nan
    touchdown_t = np.nan

    log = {k: np.zeros(n) for k in
           ["t", "V_batt", "I_batt", "soc", "energy_Wh", "phi_cmd", "theta_cmd", "psi_cmd", "phase"]}
    log.update({"state": np.zeros((n, 12)), "v_world": np.zeros((n, 3)),
                "ref_pos": np.zeros((n, 3)), "ref_vel": np.zeros((n, 3)),
                "throttle": np.zeros((n, 4)), "omega": np.zeros((n, 4)),
                "thrust": np.zeros((n, 4)), "i_motor": np.zeros((n, 4)),
                "armed": np.zeros(n, bool), "contact": np.zeros(n, bool)})

    prev_vz = 0.0
    k_last = n - 1
    for k in range(n):
        t = k * dt
        ref, seg_idx = mission.sample(t)

        # ---- flight control computer ----
        if armed and not landed:
            delta, info = ctrl.update(state, ref, batt.voltage, airborne_allowed=not ref.on_ground)
        else:
            delta, info = np.zeros(4), {"phi_cmd": 0.0, "theta_cmd": 0.0, "psi_cmd": ref.yaw}

        # ---- propulsion ----
        fz, mz = props.loads(state[VEL], state[OMG], omega)
        omega_next, i_batt, i_motor, _ = motor_esc_step(delta, batt.voltage, omega, mz, armed, dt)
        i_batt += P.AVIONICS_POWER / max(batt.voltage, 1.0)
        v_batt, disarm = batt.step(i_batt, dt)
        if disarm and armed:
            armed = False
            if verbose:
                print(f"  !! battery cut-off at t = {t:.1f} s")

        # ---- log (values at time t) ----
        v_w = world_velocity(state)
        log["t"][k] = t
        log["state"][k] = state
        log["v_world"][k] = v_w
        log["ref_pos"][k] = ref.pos
        log["ref_vel"][k] = ref.vel
        log["phi_cmd"][k], log["theta_cmd"][k], log["psi_cmd"][k] = info["phi_cmd"], info["theta_cmd"], info["psi_cmd"]
        log["throttle"][k] = delta
        log["omega"][k] = omega
        log["thrust"][k] = fz
        log["i_motor"][k] = i_motor
        log["V_batt"][k], log["I_batt"][k] = v_batt, i_batt
        log["soc"][k], log["energy_Wh"][k] = batt.soc, batt.energy_used_Wh
        log["phase"][k] = seg_idx
        log["armed"][k] = armed

        # ---- 6-DOF integration + ground contact ----
        state = rk4_step(state, fz, mz, dt)
        omega = omega_next
        prev_vz = v_w[2]
        state, contact = ground_filter(state, armed, dt)
        log["contact"][k] = contact

        # ---- touchdown detection during the landing phase -> disarm ----
        if ref.landing and contact and not landed:
            landed = True
            armed = False
            touchdown_vz, touchdown_t = prev_vz, t + dt
            if verbose:
                print(f"  touchdown at t = {touchdown_t:.2f} s, vertical speed = {touchdown_vz*100:.3f} cm/s")
        # end the run 3 s after touchdown
        if landed and t > touchdown_t + 3.0:
            k_last = k
            break

    for key in log:
        log[key] = log[key][:k_last + 1]
    log["dt"] = dt
    log["touchdown_vz"] = touchdown_vz
    log["touchdown_t"] = touchdown_t
    log["phases"] = mission.phase_bounds()
    log["mass"] = P.MASS
    return log
