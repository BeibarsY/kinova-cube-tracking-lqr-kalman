"""Closed-loop simulation: cube trajectory -> ZED (fps, latency, noise) -> [KF | raw] -> controller
(40 Hz) -> twist with dead time -> first-order velocity plant per axis (+ optional ripple and
start-from-rest delay, as measured in stage 2). Integration step 1 ms.

Cube estimate modes:
  'kf'  : CubeKF, measurement stamped with its capture time, predicted to the controller tick
  'raw' : last detection as is (no latency compensation); velocity = finite difference over
          the last 3 detections (~45 ms) for the feedforward
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kalman import CubeKF


@dataclass
class SimCfg:
    Ts: float = 0.025
    fps: float = 46.0
    cam_latency: float = 0.013      # capture -> frame in Python
    det_time: float = 0.005
    meas_noise: tuple = (0.00007, 0.00012)
    plant: dict = field(default_factory=dict)   # {"x": (tau, K, L), "y": ...}  TRUE plant
    ripple: bool = True             # 5-10 Hz velocity ripple, amplitude min(5 mm/s, 0.4|v|)
    start_delay: float = 0.10       # extra dead time when starting from rest (0 = off)
    kf: dict = field(default_factory=dict)      # q, r_xy
    seed: int = 0


def simulate(ctrl, traj, T, cfg: SimCfg, mode="kf", p0=None):
    """traj(t) -> (cx, cy). Returns dict of arrays sampled at 1 ms + controller log."""
    rng = np.random.default_rng(cfg.seed)
    dt = 0.001
    n = int(T / dt)
    t = np.arange(n) * dt
    C = np.array([traj(tt) for tt in t])
    p = np.array(C[0] if p0 is None else p0, float)
    v = np.zeros(2)
    tau = np.array([cfg.plant["x"][0], cfg.plant["y"][0]])
    K = np.array([cfg.plant["x"][1], cfg.plant["y"][1]])
    L = np.array([cfg.plant["x"][2], cfg.plant["y"][2]])
    ctrl.reset(p)
    kf = CubeKF(cfg.kf["q"], tuple(cfg.kf["r_xy"])) if mode == "kf" else None
    # camera frames
    t_cap = np.arange(0, T, 1.0 / cfg.fps) + rng.uniform(0, 1.0 / cfg.fps)
    t_avail = t_cap + cfg.cam_latency + cfg.det_time
    Z = np.array([traj(tc) for tc in t_cap]) + rng.normal(0, 1, (len(t_cap), 2)) * np.array(cfg.meas_noise)
    fi = 0
    raw_hist = []           # (t_cap, z) of received detections
    # commands: list of (t_effective_x, t_effective_y, u)
    cmds_t, cmds_u = [], []
    u_in = np.zeros(2)
    cptr = [0, 0]
    rest_since = 0.0
    last_cmd_zero = True
    ph = [np.random.default_rng(cfg.seed + 1).uniform(0, 2 * np.pi, 2) for _ in range(2)]
    P_log, U_log, Cest_log, sat_log, tk_log = np.zeros((n, 2)), [], [], [], []
    next_tick = 0.0
    for i in range(n):
        ti = t[i]
        # deliver camera frames
        while fi < len(t_avail) and t_avail[fi] <= ti:
            if kf is not None:
                kf.update(t_cap[fi], Z[fi])
            raw_hist.append((t_cap[fi], Z[fi]))
            fi += 1
        # controller tick
        if ti >= next_tick - 1e-9:
            next_tick += cfg.Ts
            if mode == "kf" and kf is not None and kf.s is not None:
                cube = kf.predict_ahead(ti)
            elif raw_hist:
                tz, z = raw_hist[-1]
                if len(raw_hist) >= 4:
                    t3, z3 = raw_hist[-4]
                    cv = (z - z3) / max(tz - t3, 1e-3)
                else:
                    cv = np.zeros(2)
                cube = np.r_[z, cv]
            else:
                cube = np.r_[C[i], 0.0, 0.0]
            u, sat = ctrl.step(p.copy(), cube)
            # start-from-rest extra delay (both axes), as seen in the step tests
            extra = 0.0
            moving_cmd = np.hypot(*u) > 1e-3
            if moving_cmd and last_cmd_zero and ti - rest_since > 0.2 and cfg.start_delay > 0:
                extra = cfg.start_delay
            if not moving_cmd and not last_cmd_zero:
                rest_since = ti
            last_cmd_zero = not moving_cmd
            cmds_t.append(ti + L + extra)
            cmds_u.append(u)
            U_log.append(u); Cest_log.append(cube); sat_log.append(sat); tk_log.append(ti)
        # apply delayed commands: each axis has its own dead time
        for ax in (0, 1):
            while cptr[ax] < len(cmds_t) and cmds_t[cptr[ax]][ax] <= ti:
                u_in[ax] = cmds_u[cptr[ax]][ax]
                cptr[ax] += 1
        # plant
        dv = (K * u_in - v) / tau
        v = v + dt * dv
        rip = np.zeros(2)
        if cfg.ripple:
            amp = np.minimum(0.005, 0.4 * np.abs(v))
            rip = amp * (0.6 * np.sin(2 * np.pi * 6.0 * ti + ph[0]) + 0.4 * np.sin(2 * np.pi * 8.5 * ti + ph[1]))
        p = p + dt * (v + rip)
        P_log[i] = p
    return {"t": t, "c": C, "p": P_log, "tk": np.array(tk_log), "u": np.array(U_log),
            "cube_est": np.array(Cest_log), "sat": np.array(sat_log)}


def metrics(r, t0=1.0, step=False):
    t, c, p = r["t"], r["c"], r["p"]
    m = t >= t0
    e = np.linalg.norm(p - c, axis=1)
    out = {"rms_mm": float(np.sqrt(np.mean(e[m] ** 2)) * 1000), "max_mm": float(e[m].max() * 1000)}
    # lag: shift of the cube trajectory that best explains the gripper
    best = (np.inf, 0)
    for lag_ms in range(0, 801, 5):
        k = lag_ms
        if k >= m.sum() // 2:
            break
        pe = p[m][k:]
        ce = c[m][: len(pe)]
        s = np.sqrt(np.mean(np.sum((pe - ce) ** 2, axis=1)))
        if s < best[0]:
            best = (s, lag_ms)
    out["lag_ms"] = float(best[1])
    out["rms_after_lag_mm"] = float(best[0] * 1000)
    u = r["u"]
    mk = r["tk"] >= t0
    out["u_rms_cm_s"] = float(np.sqrt(np.mean(np.sum(u[mk] ** 2, axis=1))) * 100)
    out["du_rms_cm_s2"] = float(np.sqrt(np.mean(np.sum(np.diff(u[mk], axis=0) ** 2, axis=1))) / 0.025 * 100)
    out["sat_pct"] = float(np.mean(r["sat"][mk]) * 100)
    if step:
        # settling: last time error > 5 mm after the jump
        js = np.where(e > 0.005)[0]
        out["settle_s"] = float(t[js[-1]] - t0) if len(js) else 0.0
        jump = np.linalg.norm(c[-1] - c[0])
        dist = np.linalg.norm(p - c[0], axis=1)
        out["overshoot_mm"] = float(max(0.0, (dist.max() - jump)) * 1000)
    return out
