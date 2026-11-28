"""Discrete LQR tracking of the cube, per axis, on a first-order-plus-dead-time velocity plant.

Plant (per axis, identified in stage 2):   p' = v,   tau v' = K u(t - L) - v
Error coordinates with velocity feedforward u = u_ff + u~, u_ff = c_v / K:
    e = p - c,  w = v - c_v   ->  same dynamics driven by u~  (exact for constant cube velocity)

Dead time L = d*Ts + eps (0 <= eps < Ts) with a ZOH command sent every Ts. In the sample interval
the plant sees u_{k-d-1} for eps seconds and u_{k-d} for Ts - eps seconds, so
    x_{k+1} = Phi x_k + G0 u_{k-d} + G1 u_{k-d-1},
    G0 = Gamma(Ts - eps),  G1 = Phi(Ts - eps) Gamma(eps).
The commands still "in flight" are states: X_k = [e, w, u_{k-1}, ..., u_{k-d-1}] -> dlqr on (Aa, Ba).
Saturation: the buffer stores the APPLIED (saturated) command, so the LQR always knows what the
robot will really do (no integrator -> no wind-up).

Robot velocity is not measured cleanly (tool_twist feedback is spiky), so a steady-state Kalman
observer on [p, v] with the same delayed-input model estimates v from the encoder position.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_discrete_are


def phi_gamma(A, B, h):
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * h)
    return E[:n, :n], E[:n, n:]


def fopdt_ab(tau, K):
    return np.array([[0.0, 1.0], [0.0, -1.0 / tau]]), np.array([[0.0], [K / tau]])


def discretize_delay(tau, K, L, Ts):
    """-> Phi, G0, G1, d, eps for the [p, v] plant with fractional input delay."""
    A, B = fopdt_ab(tau, K)
    d = int(np.floor(L / Ts + 1e-9))
    eps = L - d * Ts
    Phi, _ = phi_gamma(A, B, Ts)
    Pa, Ga = phi_gamma(A, B, Ts - eps)
    _, Gb = phi_gamma(A, B, eps)
    return Phi, Ga, Pa @ Gb, d, eps


def augmented(tau, K, L, Ts):
    """Augmented [x(2); u_{k-1} .. u_{k-d-1}] model -> Aa, Ba, d."""
    Phi, G0, G1, d, _ = discretize_delay(tau, K, L, Ts)
    nb = d + 1
    n = 2 + nb
    Aa, Ba = np.zeros((n, n)), np.zeros((n, 1))
    Aa[:2, :2] = Phi
    col = lambda j: 2 + j - 1          # buffer slot of u_{k-j}
    if d == 0:
        Ba[:2] += G0
    else:
        Aa[:2, col(d):col(d) + 1] += G0
    Aa[:2, col(d + 1):col(d + 1) + 1] += G1
    Ba[2, 0] = 1.0
    for j in range(2, nb + 1):
        Aa[col(j), col(j - 1)] = 1.0
    return Aa, Ba, d


def dlqr(A, B, Q, R):
    P = solve_discrete_are(A, B, Q, R)
    G = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return G, P


@dataclass
class AxisModel:
    tau: float
    K: float
    L: float


class AxisLQR:
    """One axis: LQR gain on the augmented error state + position/velocity observer."""

    def __init__(self, m: AxisModel, Ts: float, qe: float, qw: float, r: float,
                 obs_qv: float = (0.004) ** 2, obs_r: float = (0.0002) ** 2, design_L: float | None = None):
        self.m, self.Ts = m, Ts
        Ld = m.L if design_L is None else design_L
        self.Aa, self.Ba, self.d = augmented(m.tau, m.K, Ld, Ts)
        Q = np.zeros_like(self.Aa)
        Q[0, 0], Q[1, 1] = qe, qw
        self.G, _ = dlqr(self.Aa, self.Ba, Q, np.array([[r]]))
        self.buf = np.zeros(self.d + 1)           # applied u~ : u_{k-1} .. u_{k-d-1}
        # observer on the absolute plant [p, v] (same delay structure, total applied u)
        self.Phi, self.G0, self.G1, self.do, _ = discretize_delay(m.tau, m.K, Ld, Ts)
        self.ubuf = np.zeros(self.do + 2)         # total applied u: u_{k}, u_{k-1}, ..., u_{k-d-1}
        Hm = np.array([[1.0, 0.0]])
        Qn = np.diag([1e-12, obs_qv * Ts])
        Pn = solve_discrete_are(self.Phi.T, Hm.T, Qn, np.array([[obs_r]]))
        self.Lo = Pn @ Hm.T @ np.linalg.inv(Hm @ Pn @ Hm.T + obs_r)    # filter (update) gain
        self.xh = None

    def reset(self, p0):
        self.buf[:] = 0
        self.ubuf[:] = 0
        self.xh = np.array([p0, 0.0])

    def observe(self, p_meas):
        """Update the [p, v] estimate with the encoder position measured at this tick."""
        if self.xh is None:
            self.reset(p_meas)
        self.xh = self.xh + (self.Lo * (p_meas - self.xh[0])).ravel()
        return self.xh

    def feedback(self, e, w):
        X = np.r_[e, w, self.buf]
        return float(-(self.G @ X)[0])

    def commit(self, u_tilde_applied, u_total_applied):
        """Store the applied commands and propagate the observer one step."""
        self.buf = np.r_[u_tilde_applied, self.buf[:-1]]
        self.ubuf = np.r_[u_total_applied, self.ubuf[:-1]]
        d = self.do
        u_new = self.ubuf[d]           # u_{k-d}
        u_old = self.ubuf[d + 1]       # u_{k-d-1}
        self.xh = self.Phi @ self.xh + (self.G0 * u_new).ravel() + (self.G1 * u_old).ravel()


def saturate(u, vmax):
    n = float(np.hypot(*u))
    return u if n <= vmax or n == 0 else u * (vmax / n)


class LQRTracker:
    """Two decoupled axes, joint |u| <= vmax saturation. cube = (cx, cy, cvx, cvy) at 'now'."""

    def __init__(self, models: dict[str, AxisModel], Ts, qe, qw, r, vmax, use_ff=True, design_L=None):
        self.ax = {k: AxisLQR(models[k], Ts, qe, qw, r, design_L=None if design_L is None else design_L[k])
                   for k in ("x", "y")}
        self.vmax, self.use_ff = vmax, use_ff

    def reset(self, p):
        for i, k in enumerate(("x", "y")):
            self.ax[k].reset(p[i])

    def step(self, p_meas, cube):
        u_ff, u_t = np.zeros(2), np.zeros(2)
        for i, k in enumerate(("x", "y")):
            a = self.ax[k]
            ph, vh = a.observe(p_meas[i])
            cv = cube[2 + i] if self.use_ff else 0.0
            u_ff[i] = cv / a.m.K
            u_t[i] = a.feedback(ph - cube[i], vh - cv)
        u = saturate(u_ff + u_t, self.vmax)
        for i, k in enumerate(("x", "y")):
            self.ax[k].commit(u[i] - u_ff[i], u[i])
        return u, float(np.hypot(*(u_ff + u_t))) > self.vmax


class PTracker:
    """Baseline: u = -Kp (p - c), saturated (no feedforward, no delay model)."""

    def __init__(self, kp, vmax):
        self.kp, self.vmax = kp, vmax

    def reset(self, p):
        pass

    def step(self, p_meas, cube):
        u = -self.kp * (np.asarray(p_meas[:2]) - np.asarray(cube[:2]))
        us = saturate(u, self.vmax)
        return us, float(np.hypot(*u)) > self.vmax
