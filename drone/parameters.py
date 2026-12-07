"""
parameters.py - Physical parameters of the quadcopter digital twin.

Every number here comes from the selected off-the-shelf components
(Holybro X500 V2 platform). Where a manufacturer value is not published,
a value from a comparable part is used and marked "ASSUMED".

Also contains the "mass_inertia" utility from the lecture slides:
    fuselage  = centre plate + battery + FCC + ESCs + margin   (solid cylinder)
    rotors    = motor + propeller                              (point masses)
    booms     = counted in the mass, ignored for inertia

Coordinate frames (used everywhere in this project)
    World frame : x forward, y left, z UP      (gravity = [0, 0, -g])
    Body frame  : x forward, y left, z UP      ("FLU", thrust along +z_body)
"""

import numpy as np

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
G = 9.81            # gravity [m/s^2]
RHO = 1.225         # sea-level air density [kg/m^3]

# --------------------------------------------------------------------------
# Component data sheet values
# --------------------------------------------------------------------------
# Frame: Holybro X500 V2 (500 mm wheelbase, 16 mm CF arms, landing gear incl.)
FRAME_MASS = 0.610              # [kg]  Holybro spec sheet ("Weight: 610 g")
WHEELBASE = 0.500               # [m]   motor-to-motor diagonal
ARM_LENGTH = WHEELBASE / 2.0    # [m]   CG -> motor axis
BOOM_MASS_EACH = 0.035          # [kg]  ASSUMED: 16 mm CF tube ~ 200 mm long (part of the 610 g)
BODY_PLATE_SIZE = 0.144         # [m]   144 x 144 mm centre plates

# Battery: Admiral 4S 5000 mAh LiPo
N_CELLS = 4                     # 4S
CAPACITY_AH = 5.0               # [Ah]
BATTERY_MASS = 0.540            # [kg]  ASSUMED: typical 4S 5000 mAh pack is 0.49-0.56 kg
BATTERY_C_RATING = 40.0         # [-]   Admiral 4S 5000 mAh 40C
BATTERY_R_INTERNAL = 0.016      # [ohm] ASSUMED: ~4 mOhm per cell
BATTERY_EFFICIENCY = 0.80       # [-]   eta_batt from lecture slide (80 % discharge efficiency)
V_CELL_MIN = 3.30               # [V]   cut-off per cell under load (disarm below this)
V_CELL_MAX = 4.20               # [V]   fully charged

# ESC: Holybro BLHeli S 20 A (x4)
ESC_MAX_CURRENT = 20.0          # [A]
ESC_EFFICIENCY = 0.95           # [-]   ASSUMED typical
ESC_MASS_EACH = 0.008           # [kg]  ASSUMED

# Motor: Holybro 2216 KV920 (x4). Holybro does not publish R / idle current,
# so values of the equivalent 2216-920KV class motor (T-Motor AIR2216 II KV920) are used.
MOTOR_KV_RPM = 920.0            # [RPM/V]
MOTOR_R = 0.115                 # [ohm] internal resistance
MOTOR_I_IDLE = 0.8              # [A]   no-load current @10 V
MOTOR_MASS_EACH = 0.064         # [kg]
MOTOR_ROTOR_INERTIA = 6.0e-6    # [kg m^2] ASSUMED: ~30 g bell at r ~ 14 mm

# Propeller: Holybro 1045 two-blade (10 in diameter, 4.5 in pitch)
N_BLADES = 2
PROP_DIAMETER_IN = 10.0
PROP_PITCH_IN = 4.5
PROP_RADIUS = PROP_DIAMETER_IN * 0.0254 / 2.0     # [m] = 0.127 m
PROP_MASS_EACH = 0.013          # [kg]  ASSUMED
PROP_CHORD = 0.017              # [m]   representative chord at 0.75R (calibrated, see README)
CL_ALPHA = 5.73                 # [1/rad] 2-D lift-curve slope
ALPHA_ZERO_LIFT = np.deg2rad(-4.0)   # [rad] cambered airfoil zero-lift angle (calibrated)
CD0 = 0.020                     # [-]   profile drag coefficient
KAPPA = 1.40                    # [-]   induced power factor

# Flight controller: Holybro Pixhawk 6X Rev 8 + PM02D-HV power module (+ wiring, GPS mast)
FCC_MASS = 0.075                # [kg]  ASSUMED (FC + power module)
AVIONICS_POWER = 5.0            # [W]   ASSUMED: FC, 3 IMUs, 2 baros, magnetometer, receiver

MASS_MARGIN = 0.10              # 10 % margin on the fuselage mass (lecture: 10-15 %)

# Fuselage modelled as a solid cylinder
FUSELAGE_RADIUS = 0.080         # [m]   ~ half diagonal of 144 mm plate
FUSELAGE_HEIGHT = 0.100         # [m]   plates + battery stack

# Fuselage drag (slide 12 term C_d * v). The project's EOM (report Sec. 2.5)
# has no drag, so it is 0 by default. Set e.g. 0.15 N/(m/s) to include it.
FUSELAGE_DRAG = 0.0             # [N/(m/s)]


# --------------------------------------------------------------------------
# Derived quantities
# --------------------------------------------------------------------------
MOTOR_KV = MOTOR_KV_RPM * 2.0 * np.pi / 60.0   # [rad/s/V]
K_T = 1.0 / MOTOR_KV                           # [N m/A]  torque constant
K_E = K_T                                      # [V s/rad] back-EMF constant (SI: Kt = Ke)

PROP_AREA = np.pi * PROP_RADIUS ** 2           # [m^2] disk area
SOLIDITY = N_BLADES * PROP_CHORD / (np.pi * PROP_RADIUS)
THETA_75 = np.arctan(0.42 * PROP_PITCH_IN / PROP_DIAMETER_IN)   # geometric pitch at 0.75R
THETA_75_EFF = THETA_75 - ALPHA_ZERO_LIFT                       # effective (camber-corrected)

# Spinning inertia: prop as a thin rod of length D, plus motor bell
I_ROTOR = PROP_MASS_EACH * (2 * PROP_RADIUS) ** 2 / 12.0 + MOTOR_ROTOR_INERTIA

V_BATT_NOMINAL = N_CELLS * 3.7
V_BATT_FULL = N_CELLS * V_CELL_MAX
BATTERY_MAX_CURRENT = BATTERY_C_RATING * CAPACITY_AH

# Rotor layout - X configuration, FLU body axes (slide 16)
#   rotor 1: front-right  (CW)      rotor 2: front-left (CCW)
#   rotor 3: rear-left    (CW)      rotor 4: rear-right (CCW)
_d = ARM_LENGTH / np.sqrt(2.0)
ROTOR_POS = np.array([[+_d, -_d, 0.0],
                      [+_d, +_d, 0.0],
                      [-_d, +_d, 0.0],
                      [-_d, -_d, 0.0]])        # [m] hub positions w.r.t. CG (body frame)
ROTOR_DIR = np.array([-1.0, +1.0, -1.0, +1.0]) # +1 = CCW (seen from above), -1 = CW
N_ROTORS = 4


def mass_inertia():
    """Lecture 'mass_inertia' utility. Returns (mass [kg], inertia matrix [kg m^2], breakdown dict)."""
    fuselage_core = (FRAME_MASS - N_ROTORS * BOOM_MASS_EACH) + BATTERY_MASS \
        + FCC_MASS + N_ROTORS * ESC_MASS_EACH
    fuselage = fuselage_core * (1.0 + MASS_MARGIN)
    rotor_unit = MOTOR_MASS_EACH + PROP_MASS_EACH
    total = fuselage + N_ROTORS * (BOOM_MASS_EACH + rotor_unit)

    # Solid cylinder (fuselage) about its centre
    r, h = FUSELAGE_RADIUS, FUSELAGE_HEIGHT
    Ixx_f = fuselage * (3 * r ** 2 + h ** 2) / 12.0
    Izz_f = 0.5 * fuselage * r ** 2

    # Point masses (motor + prop) via parallel axis theorem
    Ixx_r = rotor_unit * np.sum(ROTOR_POS[:, 1] ** 2 + ROTOR_POS[:, 2] ** 2)
    Iyy_r = rotor_unit * np.sum(ROTOR_POS[:, 0] ** 2 + ROTOR_POS[:, 2] ** 2)
    Izz_r = rotor_unit * np.sum(ROTOR_POS[:, 0] ** 2 + ROTOR_POS[:, 1] ** 2)

    I = np.diag([Ixx_f + Ixx_r, Ixx_f + Iyy_r, Izz_f + Izz_r])
    breakdown = {
        "fuselage (incl. margin)": fuselage,
        "booms (4x)": N_ROTORS * BOOM_MASS_EACH,
        "motors (4x)": N_ROTORS * MOTOR_MASS_EACH,
        "propellers (4x)": N_ROTORS * PROP_MASS_EACH,
        "battery (inside fuselage)": BATTERY_MASS,
        "total": total,
    }
    return total, I, breakdown


MASS, INERTIA, MASS_BREAKDOWN = mass_inertia()
INERTIA_INV = np.linalg.inv(INERTIA)
WEIGHT = MASS * G


def summary():
    """Print a short parameter summary (useful for the report)."""
    print("=" * 62)
    print(" Quadcopter digital twin - Holybro X500 V2 configuration")
    print("=" * 62)
    for k, v in MASS_BREAKDOWN.items():
        print(f"  {k:<28s}: {v*1000:8.1f} g")
    print(f"  Ixx, Iyy, Izz                : {INERTIA[0,0]:.4f}, {INERTIA[1,1]:.4f}, {INERTIA[2,2]:.4f} kg m^2")
    print(f"  Arm length                   : {ARM_LENGTH*1000:.0f} mm")
    print(f"  Motor Kv / Kt                : {MOTOR_KV_RPM:.0f} RPM/V / {K_T:.5f} N m/A")
    print(f"  Prop R / solidity / theta75  : {PROP_RADIUS:.3f} m / {SOLIDITY:.3f} / "
          f"{np.rad2deg(THETA_75):.1f} deg (eff. {np.rad2deg(THETA_75_EFF):.1f} deg)")
    print(f"  Battery                      : {N_CELLS}S {CAPACITY_AH*1000:.0f} mAh, "
          f"{V_BATT_FULL:.1f} V full")
    print("=" * 62)


if __name__ == "__main__":
    summary()
