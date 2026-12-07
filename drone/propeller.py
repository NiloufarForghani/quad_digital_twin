"""
propeller.py - Propeller module using Blade Element Momentum Theory (lecture slide 'Propeller Module').

propeller_loads:
    1. hub positions r_pos (body frame, w.r.t. CG)
    2. V_tip = Omega * R   (capped to a small value when Omega -> 0 to avoid a singularity)
    3. V_hub_i = V_body + omega_body x r_pos_i
    4. mu_i    = V_hub_i / V_tip ;  mu_sq = in-plane advance ratio squared ;  lambda_c = mu_z (climb)
bemt_coefficients:
    C_T      = (sigma * Cl_alpha / 2) * [ theta75/3 * (1 + 3/2 mu^2) - (lambda_c + lambda_i)/2 ]
    lambda_i = C_T / ( 2 * sqrt(mu^2 + (lambda_c + lambda_i)^2) )      (solved iteratively)
    C_P      = kappa*lambda_i*C_T + lambda_c*C_T + sigma*Cd0/8 * (1 + 4.65 mu^2)
propeller_coefficients:
    T  = C_T * rho * A * (Omega R)^2
    Mz = C_P * rho * A * (Omega R)^2 * R

NOTE: coefficients use the standard rotorcraft normalisation rho*A*(Omega R)^2. The slide writes
1/2*rho*A*(Omega R)^2; either works as long as C_T, lambda_i and C_P use the same one.
"""

import numpy as np
from . import parameters as P

_SIG_CLA_2 = 0.5 * P.SOLIDITY * P.CL_ALPHA
_V_TIP_MIN = 1.0          # [m/s] singularity cap
_N_ITER = 12


def bemt_coefficients(mu_sq, lam_c, lam_i_guess=None, n_iter=_N_ITER):
    """Vectorised BEMT solve. Returns (C_T, C_P, lambda_i)."""
    mu_sq = np.asarray(mu_sq, float)
    lam_c = np.asarray(lam_c, float)
    lam_i = np.full_like(mu_sq, 0.05) if lam_i_guess is None else np.array(lam_i_guess, float)
    for _ in range(n_iter):
        ct = _SIG_CLA_2 * (P.THETA_75_EFF / 3.0 * (1.0 + 1.5 * mu_sq) - 0.5 * (lam_c + lam_i))
        ct = np.maximum(ct, 0.0)
        lam_new = ct / (2.0 * np.sqrt(mu_sq + (lam_c + lam_i) ** 2 + 1e-8))
        lam_i = 0.5 * lam_i + 0.5 * lam_new          # relaxed fixed-point iteration
    ct = np.maximum(_SIG_CLA_2 * (P.THETA_75_EFF / 3.0 * (1.0 + 1.5 * mu_sq) - 0.5 * (lam_c + lam_i)), 0.0)
    cp = P.KAPPA * lam_i * ct + lam_c * ct + P.SOLIDITY * P.CD0 / 8.0 * (1.0 + 4.65 * mu_sq)
    return ct, np.maximum(cp, 0.0), lam_i


class Propellers:
    """Holds the BEMT inflow state (warm start) for the 4 rotors."""

    def __init__(self):
        self.lam_i = np.full(P.N_ROTORS, 0.05)

    def loads(self, v_body, omega_body, omega_rotor):
        """Returns thrust Fz (x4) [N] and aerodynamic torque Mz (x4) [N m] (both >= 0)."""
        v_hub = v_body[None, :] + np.cross(omega_body[None, :], P.ROTOR_POS)   # (4,3)
        v_tip_true = omega_rotor * P.PROP_RADIUS
        v_tip = np.maximum(v_tip_true, _V_TIP_MIN)
        mu = v_hub / v_tip[:, None]
        mu_sq = mu[:, 0] ** 2 + mu[:, 1] ** 2
        lam_c = mu[:, 2]
        ct, cp, self.lam_i = bemt_coefficients(mu_sq, lam_c, self.lam_i)
        q_dyn = P.RHO * P.PROP_AREA * v_tip_true ** 2
        return ct * q_dyn, cp * q_dyn * P.PROP_RADIUS


# Hover coefficients (mu = 0, lambda_c = 0) - used by the controller's constant-C_T inversion
CT_HOVER, CP_HOVER, LAMBDA_I_HOVER = (float(x[0]) for x in bemt_coefficients(np.zeros(1), np.zeros(1), n_iter=200))
K_THRUST = CT_HOVER * P.RHO * P.PROP_AREA * P.PROP_RADIUS ** 2          # T  = K_THRUST * Omega^2
K_TORQUE = CP_HOVER * P.RHO * P.PROP_AREA * P.PROP_RADIUS ** 3          # Mz = K_TORQUE * Omega^2
TORQUE_TO_THRUST = K_TORQUE / K_THRUST                                  # C_PT ratio [m]


if __name__ == "__main__":
    print(f"C_T,hover = {CT_HOVER:.5f}, C_P,hover = {CP_HOVER:.6f}, lambda_i = {LAMBDA_I_HOVER:.4f}")
    print(f"Torque/thrust ratio = {TORQUE_TO_THRUST*1000:.2f} mm")
    # Compare with published 2216-920KV + 1045 static test points (16 V)
    for rpm, t_g, q_nm in [(4042, 210, 0.03), (4469, 259, 0.04), (4855, 309, 0.05)]:
        w = rpm * 2 * np.pi / 60
        print(f"  {rpm} RPM: model {K_THRUST*w**2/9.81*1000:5.0f} g / {K_TORQUE*w**2:.3f} N m"
              f"   test {t_g} g / {q_nm:.2f} N m")
