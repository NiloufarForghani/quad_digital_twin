"""
rotations.py - Kinematics utilities (report Section 2.2, lecture 'euler_to_rotmat').

Z-Y-X (yaw-pitch-roll) Euler sequence:
    R_body_in_world = Rz(psi) @ Ry(theta) @ Rx(phi)                      (eq. 11)
    q_dot           = R_body_in_world @ v_B                              (eq. 12)
    omega_B         = [ (Ry Rx)^T e_z ,  Rx^T e_y ,  e_x ] [psi_dot, theta_dot, phi_dot]^T   (eq. 16)
    Theta_dot       = inverse of the matrix above @ omega_B             (eq. 17)
"""

import numpy as np

E_X = np.array([1.0, 0.0, 0.0])
E_Y = np.array([0.0, 1.0, 0.0])
E_Z = np.array([0.0, 0.0, 1.0])

# Keep |theta| away from 90 deg (gimbal lock of the z-y-x sequence)
_MAX_COS_THETA_GUARD = 1e-6


def Rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])      # eq. 8


def Ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])      # eq. 9


def Rx(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])      # eq. 10


def rot_body_to_world(psi, theta, phi):
    """R_body_in_world = Rz Ry Rx (eq. 11). Maps body-frame vectors into the world frame."""
    return Rz(psi) @ Ry(theta) @ Rx(phi)


def euler_rate_matrix(theta, phi):
    """
    Matrix M such that omega_B = M @ [psi_dot, theta_dot, phi_dot]   (eq. 16)
    Columns: yaw axis (world z) seen in body, pitch axis (intermediate y) seen in body, roll axis.
    """
    col_yaw = (Ry(theta) @ Rx(phi)).T @ E_Z
    col_pitch = Rx(phi).T @ E_Y
    col_roll = E_X
    return np.column_stack([col_yaw, col_pitch, col_roll])


def euler_rates(theta, phi, omega_B):
    """
    [psi_dot, theta_dot, phi_dot] = M^-1 @ omega_B  (eq. 17), written out explicitly:
        psi_dot   = (q sin(phi) + r cos(phi)) / cos(theta)
        theta_dot =  q cos(phi) - r sin(phi)
        phi_dot   =  p + q sin(phi) tan(theta) + r cos(phi) tan(theta)
    """
    p, q, r = omega_B
    sphi, cphi = np.sin(phi), np.cos(phi)
    cth = np.cos(theta)
    if abs(cth) < _MAX_COS_THETA_GUARD:
        cth = np.copysign(_MAX_COS_THETA_GUARD, cth)
    tth = np.sin(theta) / cth
    psi_dot = (q * sphi + r * cphi) / cth
    theta_dot = q * cphi - r * sphi
    phi_dot = p + q * sphi * tth + r * cphi * tth
    return np.array([psi_dot, theta_dot, phi_dot])


def wrap_angle(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


if __name__ == "__main__":
    # Self-check: explicit eq. 17 must equal the numerical inverse of eq. 16
    rng = np.random.default_rng(0)
    for _ in range(5):
        th, ph = rng.uniform(-1.2, 1.2, 2)
        w = rng.normal(size=3)
        a = euler_rates(th, ph, w)
        b = np.linalg.solve(euler_rate_matrix(th, ph), w)
        assert np.allclose(a, b), (a, b)
    print("rotations.py self-check passed: eq. 17 == inverse(eq. 16)")
