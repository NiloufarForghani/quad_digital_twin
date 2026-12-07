"""
ground.py - Ground contact filter (lecture 'ground_model').

If z <= 0 (drone resting on / touching the ground):
    z -> max(0, z),  vertical velocity -> max(0, v_z)
    roll, pitch, p, q -> 0;  r -> r only if armed, else 0
    horizontal velocity decays with a sliding time constant tau_slide = 0.1 s

z = 0 is the altitude of the CoM when the drone sits on its landing gear, so "z" is
the height gained above the resting position (1 m above ground  <=>  z = 1 m).
"""

import numpy as np
from .dynamics import Z, THETA, PHI, U, V, W, PP, QQ, RR

TAU_SLIDE = 0.1


def ground_filter(state, armed, dt):
    """Returns (filtered_state, in_contact)."""
    if state[Z] > 0.0:
        return state, False
    s = state.copy()
    s[Z] = 0.0
    # On the ground the body is level (phi = theta = 0), so body w == world v_z
    s[PHI] = 0.0
    s[THETA] = 0.0
    s[W] = max(0.0, s[W])
    s[PP] = 0.0
    s[QQ] = 0.0
    s[RR] = s[RR] if armed else 0.0
    decay = np.exp(-dt / TAU_SLIDE)
    s[U] *= decay
    s[V] *= decay
    return s, True
