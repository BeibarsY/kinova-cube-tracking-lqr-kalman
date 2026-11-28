#!/usr/bin/env python3
"""Stage 2a fit: first order + dead time per axis from the step log.

    tau * dv/dt = K * u(t - L) - v

u(t): commanded velocity, zero-order hold from the moment the twist RPC was CALLED (t_call);
v(t): tool velocity from the 250 Hz positions (resampled to 2 ms, Savitzky-Golay derivative,
centred -> no phase lag). The robot's tool_twist feedback is too noisy (spikes) to be used.
For each L on a 1 ms grid, (tau, K) by least squares; best L = min SSE.
Output: config/plant_model.yaml, data/ident/plots/*.png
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
from scipy.optimize import least_squares  # noqa: E402
from scipy.signal import lfilter, savgol_filter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 0.002
TS = 0.025


def load(tag=None):
    d = os.path.join(ROOT, "data", "ident")
    cmdf = sorted(glob.glob(os.path.join(d, f"steps_{tag or '*'}_cmd.csv")))[-1]
    fbf = cmdf.replace("_cmd.csv", "_fb.csv")
    return (np.genfromtxt(cmdf, delimiter=",", names=True), np.genfromtxt(fbf, delimiter=",", names=True),
            os.path.basename(cmdf).replace("_cmd.csv", ""))


def simulate(u, tau, K, L, dt=DT):
    n_del = int(round(L / dt))
    ud = np.r_[np.zeros(n_del), u[:len(u) - n_del]] if n_del else u
    a = np.exp(-dt / tau)
    return lfilter([0.0, K * (1 - a)], [1.0, -a], ud)


def fit_axis(t, u, v, mask):
    best = None
    for L_ms in range(0, 251, 5):
        L = L_ms / 1000

        def res(p):
            return (simulate(u, p[0], p[1], L) - v)[mask]
        r = least_squares(res, [0.05, 1.0], bounds=([0.003, 0.5], [1.0, 1.5]))
        sse = float(np.sum(r.fun ** 2))
        if best is None or sse < best[0]:
            best = (sse, r.x[0], r.x[1], L)
    # refine L on 0.5 ms grid around the best
    sse0, tau0, K0, L0 = best
    for L in np.arange(max(0, L0 - 0.005), L0 + 0.0055, 0.001):
        r = least_squares(lambda p: (simulate(u, p[0], p[1], L) - v)[mask], [tau0, K0],
                          bounds=([0.003, 0.5], [1.0, 1.5]))
        sse = float(np.sum(r.fun ** 2))
        if sse < best[0]:
            best = (sse, r.x[0], r.x[1], float(L))
    sse, tau, K, L = best
    vm = simulate(u, tau, K, L)
    resid = (vm - v)[mask]
    r2 = 1 - np.sum(resid ** 2) / np.sum((v[mask] - v[mask].mean()) ** 2)
    return {"tau": float(tau), "K": float(K), "L": float(L), "rms_mm_s": float(np.sqrt(np.mean(resid ** 2)) * 1000),
            "r2": float(r2)}, vm


def main():
    cmd, fb, tag = load(sys.argv[1] if len(sys.argv) > 1 else None)
    t0 = cmd["t_call"][0]
    t = np.arange(t0 - 0.5, fb["t"][-1], DT)
    # command ZOH from t_call
    idx = np.searchsorted(cmd["t_call"], t, side="right") - 1
    ux = np.where(idx >= 0, cmd["vx"][np.clip(idx, 0, None)], 0.0)
    uy = np.where(idx >= 0, cmd["vy"][np.clip(idx, 0, None)], 0.0)
    win = 41  # 82 ms
    vel = {}
    for ax in ("x", "y"):
        pos = np.interp(t, fb["t"], fb[ax])
        vel[ax] = savgol_filter(pos, win, 2, deriv=1, delta=DT)
    rpc = (cmd["t_ret"] - cmd["t_call"]) * 1000
    dcall = np.diff(cmd["t_call"]) * 1000
    print(f"{tag}: twist RPC duration mean {rpc.mean():.1f} ms (max {rpc.max():.1f}); "
          f"command period mean {dcall.mean():.1f} ms (max {dcall.max():.1f})")
    out = {"source": tag, "Ts": TS, "model": "tau*dv/dt = K*u(t-L) - v  (u = commanded twist, from RPC call)"}
    os.makedirs(os.path.join(ROOT, "data", "ident", "plots"), exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
    for k, (ax, u) in enumerate((("x", ux), ("y", uy))):
        active = np.abs(u) > 0
        on = np.where(active)[0]
        mask = np.zeros_like(active)
        mask[max(0, on[0] - 250):min(len(t), on[-1] + 750)] = True     # this axis' segment
        res, vm = fit_axis(t, u, vel[ax], mask)
        # per amplitude (linearity check)
        per_amp = {}
        for amp in (0.01, 0.02):
            onA = np.where(np.isclose(np.abs(u), amp))[0]
            mA = np.zeros_like(mask)
            mA[max(0, onA[0] - 250):min(len(t), onA[-1] + 750)] = True
            rA, _ = fit_axis(t, u, vel[ax], mA)
            per_amp[f"{amp*100:.0f}cm/s"] = {k_: round(v_, 4) for k_, v_ in rA.items()}
        res["per_amplitude"] = per_amp
        a = np.exp(-TS / res["tau"])
        res["discrete_Ts"] = {"a": float(a), "b": float(res["K"] * (1 - a)),
                              "delay_steps": float(res["L"] / TS)}
        out[ax] = res
        print(f"axis {ax}: tau = {res['tau']*1000:.1f} ms, L = {res['L']*1000:.1f} ms, K = {res['K']:.3f}, "
              f"fit rms {res['rms_mm_s']:.2f} mm/s, R^2 {res['r2']:.4f}")
        for name, r_ in per_amp.items():
            print(f"     {name}: tau {r_['tau']*1000:.1f} ms, L {r_['L']*1000:.1f} ms, K {r_['K']:.3f}, R^2 {r_['r2']:.4f}")
        sl = slice(max(0, on[0] - 250), min(len(t), on[0] + int(14 / DT)))
        tt = t[sl] - t0
        axes[k].plot(tt, u[sl] * 100, "k--", lw=1, label="command")
        axes[k].plot(tt, vel[ax][sl] * 100, color="#1565c0", lw=1.2, label="measured (from pose)")
        axes[k].plot(tt, vm[sl] * 100, color="#d84315", lw=1, label=f"model tau={res['tau']*1000:.0f} ms, L={res['L']*1000:.0f} ms")
        axes[k].set_ylabel(f"v_{ax} [cm/s]")
        axes[k].legend(loc="upper right", fontsize=8)
        axes[k].grid(alpha=0.3)
    axes[1].set_xlabel("time [s]")
    fig.suptitle("Gen3 Lite twist velocity step response (first 14 s of each axis)")
    fig.tight_layout()
    png = os.path.join(ROOT, "data", "ident", "plots", f"{tag}_fit.png")
    fig.savefig(png, dpi=110)
    # zoom on one step
    fig2, ax2 = plt.subplots(1, 2, figsize=(13, 4))
    for k, (ax, u) in enumerate((("x", ux), ("y", uy))):
        jumps = np.where((np.abs(np.diff(u)) > 0.015))[0]
        j = jumps[0]
        sl = slice(j - 50, j + 250)
        r = out[ax]
        vm = simulate(u, r["tau"], r["K"], r["L"])
        ax2[k].plot((t[sl] - t[j]) * 1000, u[sl] * 100, "k--", label="command")
        ax2[k].plot((t[sl] - t[j]) * 1000, vel[ax][sl] * 100, color="#1565c0", label="measured")
        ax2[k].plot((t[sl] - t[j]) * 1000, vm[sl] * 100, color="#d84315", label="model")
        ax2[k].set_xlabel("time from command [ms]"); ax2[k].set_ylabel(f"v_{ax} [cm/s]")
        ax2[k].grid(alpha=0.3); ax2[k].legend(fontsize=8); ax2[k].set_title(f"axis {ax}: 2 cm/s step")
    fig2.tight_layout()
    png2 = png.replace("_fit.png", "_zoom.png")
    fig2.savefig(png2, dpi=110)
    out["rpc_ms_mean"] = float(rpc.mean())
    with open(os.path.join(ROOT, "config", "plant_model.yaml"), "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print("saved config/plant_model.yaml,", png, png2)


if __name__ == "__main__":
    main()
