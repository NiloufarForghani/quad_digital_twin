"""
battery.py - Battery module (lecture slide 'Battery Module').

    1. DoD_next   = DoD_now + I_batt * dt / (C_Ah * 3600 * eta_batt)
    2. V_batt     = Ns * V_chem_cell(DoD_next) - I_batt * R_batt
    3. Disarm if V_batt <= Ns * V_min_cell

battery_ocv_polynomial:
    The open-circuit-voltage vs depth-of-discharge curve is a 5th-order polynomial
    fitted to a representative LiPo discharge curve (V_chem limited to 2.5-4.2 V).
"""

import numpy as np
from . import parameters as P

# Representative LiPo cell open-circuit voltage vs depth of discharge (DoD = q / C_Ah).
# (Typical high-discharge LiPo curve; replace with the Admiral datasheet curve if available.)
_DOD_PTS = np.array([0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00])
_VOC_PTS = np.array([4.20, 4.12, 4.06, 3.98, 3.92, 3.87, 3.82, 3.79, 3.75, 3.70, 3.60, 3.45, 3.20])

OCV_POLY = np.polyfit(_DOD_PTS, _VOC_PTS, 5)       # >= 5th order, as recommended on the slide


def ocv_cell(dod):
    """battery_ocv_polynomial: chemical (open-circuit) cell voltage as a function of DoD."""
    dod = np.clip(dod, 0.0, 1.0)
    return float(np.clip(np.polyval(OCV_POLY, dod), 2.5, 4.2))


class Battery:
    def __init__(self, dod0=0.0):
        self.dod = dod0
        self.voltage = P.N_CELLS * ocv_cell(dod0)
        self.current = 0.0
        self.energy_used_Wh = 0.0
        self.disarm = False

    @property
    def soc(self):
        return 1.0 - self.dod

    def step(self, i_batt, dt):
        """Advance the battery by dt with current draw i_batt [A]. Returns (V_batt_next, disarm_flag)."""
        i_batt = float(np.clip(i_batt, 0.0, P.BATTERY_MAX_CURRENT))     # C-rating clip
        self.current = i_batt
        self.dod += i_batt * dt / (P.CAPACITY_AH * 3600.0 * P.BATTERY_EFFICIENCY)
        v_chem = P.N_CELLS * ocv_cell(self.dod)
        self.voltage = v_chem - i_batt * P.BATTERY_R_INTERNAL
        self.energy_used_Wh += self.voltage * i_batt * dt / 3600.0
        if self.voltage <= P.N_CELLS * P.V_CELL_MIN or self.dod >= 1.0:
            self.disarm = True
        return self.voltage, self.disarm
