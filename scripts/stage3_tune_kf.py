#!/usr/bin/env python3
"""Stage 3: tune / evaluate the cube Kalman filter on a hand-moved recording (offline).

R   from the still segments (first 8 s, last 6 s): per-axis std of first differences / sqrt(2)
    (robust to a slow drift / a nudge).
q   grid search: minimise the RMS error of the position predicted h seconds ahead vs the
    (interpolated) measurement at t+h, on the moving part. Horizons: 0, 20, 80, 150, 250 ms.
Baselines: hold last measurement; extrapolate with the finite difference of the last 2 frames.
Measurement time = frame time - camera latency (config/camera_delay.yaml).
Output: config/kalman.yaml, data/kalman/plots/*.png
"""
from __future__ import annotations

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from robt615.kalman import CubeKF  # noqa: E402

HORIZONS = [0.0, 0.02, 0.08, 0.15, 0.25]
H_DESIGN = 0.08     # ~ vision 19 ms + robot dead time ~60 ms
MOVING = (8.0, 54.0)


def load():
    f = sorted(glob.glob(os.path.join(ROOT, "data", "kalman", "cube_*.csv")))[-1]
    d = np.genfromtxt(f, delimiter=",", names=True)
    cam = yaml.safe_load(open(os.path.join(ROOT, "config", "camera_delay.yaml")))
    t = d["t_frame"] - cam["motion_to_frame_s"]
    z = np.c_[d["x"], d["y"]]
    seen = d["seen"] > 0
    return os.path.basename(f), t - t[0], z, seen


def noise_R(t, z, seen):
    rs = []
    for a, b in ((0.0, 8.0), (t[-1] - 6.0, t[-1])):
        m = seen & (t >= a) & (t < b)
        dz = np.diff(z[m], axis=0)
        mad = np.median(np.abs(dz - np.median(dz, axis=0)), axis=0)
        rs.append(1.4826 * mad / np.sqrt(2))      # robust: the cube was nudged in a 'still' phase
    return np.mean(rs, axis=0)


def run_kf(t, z, seen, q, r):
    kf = CubeKF(q, tuple(r))
    states = np.full((len(t), 4), np.nan)
    for k in range(len(t)):
        kf.update(t[k], z[k] if seen[k] else None)
        if kf.s is not None:
            kf.predict_to(t[k])
            states[k] = kf.s
    return states, kf


def pred_errors(t, z, seen, states, h, mask):
    """RMS |pred(t_k + h) - meas(t_k + h)| over k in mask (measurement interpolated, both seen)."""
    tq = t + h
    ok = mask & (tq <= t[-1])
    zx = np.interp(tq, t[seen], z[seen, 0]); zy = np.interp(tq, t[seen], z[seen, 1])
    px = states[:, 0] + states[:, 2] * h; py = states[:, 1] + states[:, 3] * h
    e = np.hypot(px - zx, py - zy)[ok]
    return float(np.sqrt(np.nanmean(e ** 2)))


def baselines(t, z, seen, h, mask):
    # hold: last seen measurement; fd: last two seen measurements extrapolated
    idx = np.maximum.accumulate(np.where(seen, np.arange(len(t)), 0))
    hold = z[idx]
    prev = np.r_[0, idx[:-1]]
    prev_seen = np.maximum.accumulate(np.where(seen, np.arange(len(t)), 0))
    # previous seen index before idx
    p2 = np.zeros_like(idx)
    last = -1; last2 = -1
    for k in range(len(t)):
        if seen[k]:
            last2, last = last, k
        p2[k] = last2 if last2 >= 0 else last
    dtp = np.maximum(t[idx] - t[p2], 1e-3)
    v = (z[idx] - z[p2]) / dtp[:, None]
    tq = t + h
    ok = mask & (tq <= t[-1])
    zq = np.c_[np.interp(tq, t[seen], z[seen, 0]), np.interp(tq, t[seen], z[seen, 1])]
    e_hold = np.linalg.norm(hold + 0 * h - zq, axis=1)[ok]
    e_fd = np.linalg.norm(hold + v * (tq - t[idx])[:, None] - zq, axis=1)[ok]
    return float(np.sqrt(np.mean(e_hold ** 2))), float(np.sqrt(np.mean(e_fd ** 2)))


def main():
    name, t, z, seen = load()
    r = noise_R(t, z, seen)
    print(f"{name}: {len(t)} frames; measurement noise r_x {r[0]*1000:.2f} mm, r_y {r[1]*1000:.2f} mm")
    mask = (t >= MOVING[0]) & (t <= MOVING[1])
    qs = np.logspace(-6, 1.5, 46)
    table = {h: [] for h in HORIZONS}
    for q in qs:
        st, _ = run_kf(t, z, seen, q, r)
        for h in HORIZONS:
            table[h].append(pred_errors(t, z, seen, st, h, mask))
    best = {h: float(qs[int(np.argmin(table[h]))]) for h in HORIZONS}
    q_star = best[H_DESIGN]
    st, kf = run_kf(t, z, seen, q_star, r)
    print(f"best q per horizon: " + ", ".join(f"{h*1000:.0f} ms: {best[h]:.3g}" for h in HORIZONS))
    print(f"chosen q = {q_star:.3g} m^2/s^3 (horizon {H_DESIGN*1000:.0f} ms); gated outliers: {kf.n_rejected}")
    rows = []
    print(" horizon |  hold last  | finite diff |  KF (q*)  |  KF best-q   [RMS mm, moving part]")
    for h in HORIZONS:
        e_hold, e_fd = baselines(t, z, seen, h, mask)
        e_kf = pred_errors(t, z, seen, st, h, mask)
        rows.append((h, e_hold, e_fd, e_kf, min(table[h])))
        print(f" {h*1000:5.0f} ms | {e_hold*1000:9.2f}   | {e_fd*1000:9.2f}   | {e_kf*1000:7.2f}   | {min(table[h])*1000:7.2f}")
    # velocity vs smoothed finite-difference reference
    from scipy.signal import savgol_filter
    tu = np.arange(t[0], t[-1], 0.01)
    zx = np.interp(tu, t[seen], z[seen, 0]); zy = np.interp(tu, t[seen], z[seen, 1])
    vref = np.c_[savgol_filter(zx, 15, 2, deriv=1, delta=0.01), savgol_filter(zy, 15, 2, deriv=1, delta=0.01)]
    vkf = np.c_[np.interp(tu, t, st[:, 2]), np.interp(tu, t, st[:, 3])]
    mu = (tu >= MOVING[0]) & (tu <= MOVING[1])
    v_rms = float(np.sqrt(np.mean(np.sum((vkf - vref) ** 2, axis=1)[mu])))
    # lag of KF velocity w.r.t. centred reference (cross-correlation)
    lags = np.arange(0, 31)
    cc = [np.sum((vkf[mu][l:] * vref[mu][:len(vref[mu]) - l])) for l in lags]
    v_lag = float(lags[int(np.argmax(cc))] * 0.01)
    print(f"KF velocity vs centred reference: rms {v_rms*100:.2f} cm/s, lag ~{v_lag*1000:.0f} ms")

    os.makedirs(os.path.join(ROOT, "data", "kalman", "plots"), exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    for h in HORIZONS:
        ax[0, 0].loglog(qs, np.array(table[h]) * 1000, label=f"h = {h*1000:.0f} ms")
    ax[0, 0].axvline(q_star, color="k", ls="--", lw=1)
    ax[0, 0].set_xlabel("q [m²/s³]"); ax[0, 0].set_ylabel("prediction RMS [mm]"); ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=.3, which="both"); ax[0, 0].set_title("q sweep")
    hs = [r_[0] * 1000 for r_ in rows]
    ax[0, 1].plot(hs, [r_[1] * 1000 for r_ in rows], "o-", label="hold last meas.")
    ax[0, 1].plot(hs, [r_[2] * 1000 for r_ in rows], "s-", label="finite difference")
    ax[0, 1].plot(hs, [r_[3] * 1000 for r_ in rows], "^-", label=f"KF q={q_star:.2g}")
    ax[0, 1].set_xlabel("prediction horizon [ms]"); ax[0, 1].set_ylabel("RMS error [mm]"); ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=.3); ax[0, 1].set_title("prediction error vs horizon (moving part)")
    sl = (t > 20) & (t < 32)
    ax[1, 0].plot(z[sl & seen, 0], z[sl & seen, 1], ".", ms=2, color="#999", label="measured")
    ax[1, 0].plot(st[sl, 0], st[sl, 1], color="#1565c0", lw=1, label="KF")
    ax[1, 0].set_aspect("equal"); ax[1, 0].set_xlabel("x [m]"); ax[1, 0].set_ylabel("y [m]")
    ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=.3); ax[1, 0].set_title("circle phase 20-32 s")
    su = (tu > 32) & (tu < 40)
    ax[1, 1].plot(tu[su], vref[su, 0] * 100, color="#999", label="v_x reference (centred)")
    ax[1, 1].plot(tu[su], vkf[su, 0] * 100, color="#1565c0", label="v_x KF")
    ax[1, 1].set_xlabel("t [s]"); ax[1, 1].set_ylabel("cm/s"); ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=.3)
    ax[1, 1].set_title("velocity, fast phase")
    fig.tight_layout()
    png = os.path.join(ROOT, "data", "kalman", "plots", name.replace(".csv", "_kf.png"))
    fig.savefig(png, dpi=110)
    out = {"q_m2_s3": q_star, "r_xy_m": [float(r[0]), float(r[1])], "gate_chi2": 13.8, "gate_min_m": 0.05, "max_rejects": 3,
           "lost_timeout_s": 0.3, "design_horizon_s": H_DESIGN, "best_q_per_horizon": {f"{h*1000:.0f}ms": v for h, v in best.items()},
           "pred_rms_mm": {f"{h*1000:.0f}ms": {"hold": round(a * 1000, 2), "finite_diff": round(b * 1000, 2), "kf": round(c * 1000, 2)}
                           for h, a, b, c, _ in rows},
           "velocity_rms_cm_s": round(v_rms * 100, 2), "velocity_lag_ms": round(v_lag * 1000),
           "source": name}
    with open(os.path.join(ROOT, "config", "kalman.yaml"), "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print("saved config/kalman.yaml,", png)


if __name__ == "__main__":
    main()
