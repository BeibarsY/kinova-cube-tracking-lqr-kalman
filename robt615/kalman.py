"""Constant-velocity Kalman filter for the cube (base-frame x, y), variable time step.

state s = [x, y, vx, vy];  continuous white-noise acceleration with spectral density q [m^2/s^3]
    per axis: F = [[1, dt], [0, 1]],  Q = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]
measurement z = [x, y] + noise, R = diag(r_x^2, r_y^2)

Measurements carry their own timestamp (frame time minus camera latency). Outliers are gated by
the Mahalanobis distance; after `max_rejects` consecutive rejections the filter re-initialises
on the measurement (a real jump, e.g. the cube was picked up and put down). No accepted
measurement for `lost_timeout` s -> lost(). Gating needs BOTH d2 > gate_chi2 and |innovation| >
gate_min_m (hand motion has accelerations the CV model considers implausible).
"""
from __future__ import annotations

import numpy as np


class CubeKF:
    def __init__(self, q: float, r_xy: tuple[float, float], gate_chi2: float = 13.8,
                 max_rejects: int = 3, lost_timeout: float = 0.3, v0_std: float = 0.3,
                 gate_min_m: float = 0.05):
        self.q = float(q)
        self.R = np.diag([r_xy[0] ** 2, r_xy[1] ** 2])
        self.gate, self.max_rejects, self.lost_timeout = gate_chi2, max_rejects, lost_timeout
        self.v0_std = v0_std
        # a measurement is an outlier only if it is statistically implausible AND far away:
        # real hand motion has sudden accelerations the CV model calls "impossible" (2026-11-26)
        self.gate_min = gate_min_m
        self.s = None
        self.P = None
        self.t = None
        self.t_last_meas = None
        self.rejects = 0
        self.n_rejected = 0

    # --- model -------------------------------------------------------------
    def _FQ(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.q
        a, b, c = q * dt ** 3 / 3, q * dt ** 2 / 2, q * dt
        Q = np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
        return F, Q

    def init(self, t, z):
        self.s = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([self.R[0, 0], self.R[1, 1], self.v0_std ** 2, self.v0_std ** 2])
        self.t = self.t_last_meas = t
        self.rejects = 0

    def predict_to(self, t):
        if self.s is None or t <= self.t:
            return
        F, Q = self._FQ(t - self.t)
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, t, z):
        """z = (x, y) or None (cube not seen). Returns 'init' | 'ok' | 'rejected' | 'reinit' | 'none'."""
        if z is None or not np.all(np.isfinite(z)):
            return "none"
        z = np.asarray(z, float)
        if self.s is None:
            self.init(t, z)
            return "init"
        self.predict_to(t)
        Hm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        y = z - Hm @ self.s
        S = Hm @ self.P @ Hm.T + self.R
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > self.gate and float(np.hypot(*y)) > self.gate_min:
            self.rejects += 1
            self.n_rejected += 1
            if self.rejects >= self.max_rejects:
                self.init(t, z)
                return "reinit"
            return "rejected"
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(4) - K @ Hm) @ self.P
        self.t_last_meas = t
        self.rejects = 0
        return "ok"

    # --- outputs -----------------------------------------------------------
    def lost(self, t_now) -> bool:
        return self.s is None or (t_now - self.t_last_meas) > self.lost_timeout

    def predict_ahead(self, t_query):
        """(x, y, vx, vy) extrapolated to t_query without changing the filter."""
        dt = t_query - self.t
        return np.array([self.s[0] + self.s[2] * dt, self.s[1] + self.s[3] * dt, self.s[2], self.s[3]])


class Median3:
    """Per-axis median of the last 3 detections, stamped with the middle detection's time.
    Removes single-frame detection glitches (5-26 mm one-frame jumps seen on a static cube,
    2026-11-26) that the KF gate must let through (real hand motion is also 'implausible');
    costs one frame of extra latency, which the KF prediction compensates."""

    def __init__(self, max_gap=0.1):
        self.buf, self.max_gap = [], max_gap

    def push(self, t, z):
        if self.buf and t - self.buf[-1][0] > self.max_gap:
            self.buf = []
        self.buf.append((t, np.asarray(z, float)))
        if len(self.buf) > 3:
            self.buf.pop(0)
        if len(self.buf) < 3:
            return None
        zs = np.array([b[1] for b in self.buf])
        return self.buf[1][0], np.median(zs, axis=0)


class SpikeGuard:
    """Hold back a detection that is > thr from the KF prediction for one frame:
    the next detection confirms it (real abrupt motion -> apply both, one frame late) or
    reverts (single-frame glitch -> drop it). Normal frames go through with no extra latency.
    (A median-of-3 prefilter also removed the glitches but cost ~1 mm at 80 ms prediction.)"""

    def __init__(self, kf: CubeKF, thr=0.004):
        self.kf, self.thr = kf, thr
        self.pending = None
        self.n_dropped = 0

    def update(self, t, z):
        kf = self.kf
        if z is None or not np.all(np.isfinite(z)):
            return kf.update(t, None)
        z = np.asarray(z, float)
        if kf.s is None:
            return kf.update(t, z)
        pred = kf.predict_ahead(t)[:2]
        if self.pending is not None:
            tp, zp = self.pending
            self.pending = None
            jump = np.linalg.norm(zp - kf.predict_ahead(tp)[:2])
            back = np.linalg.norm(z - pred)
            if back < 0.5 * jump:                          # came back to the prediction: glitch
                self.n_dropped += 1
                return kf.update(t, z)
            kf.update(tp, zp)                              # otherwise real motion: apply both
            return kf.update(t, z)
        if np.linalg.norm(z - pred) > self.thr:
            self.pending = (t, z)
            return "held"
        return kf.update(t, z)


class CubeEstimator:
    """KF + SpikeGuard + raw history + 'lost' logic used by the real-time tracker (testable offline).

    Fixes (2026-11-26 dry run): after an occlusion the KF kept its old (fast) velocity, the first new
    detections were gated out, 'seen' was based on raw detections, so tracking resumed on a 1-2 s
    extrapolation (estimate jumped 30-40 cm). Now: reset the KF when the cube is lost, 'lost' is
    based on ACCEPTED measurements, velocity extrapolation is capped, and the controller treats an
    estimate jump > max_jump between ticks as lost.
    """

    def __init__(self, q, r_xy, gate_chi2=13.8, max_rejects=3, lost_timeout=0.3, gate_min_m=0.05,
                 spike_thr=0.002, max_extrap=0.1):
        self.kf = CubeKF(q, r_xy, gate_chi2, max_rejects, lost_timeout, gate_min_m=gate_min_m)
        self.guard = SpikeGuard(self.kf, spike_thr)
        self.lost_timeout, self.max_extrap = lost_timeout, max_extrap
        self.raw = []
        self.t_last_det = -1e9
        self.n_resets = 0

    def detection(self, t_meas, xy):
        """xy None = not detected in this frame. Returns the KF status string."""
        if xy is not None and t_meas - self.t_last_det > self.lost_timeout and self.kf.s is not None:
            self.kf.s = None                    # re-acquisition after a loss: start fresh
            self.guard.pending = None
            self.n_resets += 1
        if xy is not None:
            self.t_last_det = t_meas
            self.raw.append((t_meas, np.asarray(xy, float)))
            if len(self.raw) > 20:
                self.raw = self.raw[-10:]
        return self.guard.update(t_meas, xy)

    def lost(self, now):
        kf = self.kf
        return kf.s is None or now - kf.t_last_meas > self.lost_timeout

    def estimate(self, now, mode):
        """-> ((x, y, vx, vy) at now, lost flag)"""
        if self.lost(now):
            return None, True
        if mode == "kf":
            s = self.kf.s
            dt = min(now - self.kf.t, self.max_extrap)
            return np.array([s[0] + s[2] * dt, s[1] + s[3] * dt, s[2], s[3]]), False
        if now - self.raw[-1][0] > self.lost_timeout:
            return None, True
        tz, z = self.raw[-1]
        if len(self.raw) >= 4:
            t3, z3 = self.raw[-4]
            cv = (z - z3) / max(tz - t3, 1e-3)
        else:
            cv = np.zeros(2)
        return np.r_[z, cv], False
