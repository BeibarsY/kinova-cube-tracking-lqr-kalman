#!/usr/bin/env python3
"""Stage 2a (moving arm): fit tau*dv/dt = K*u(t-L) - v on the chirp run (0.2-2 Hz, 2 cm/s),
time domain (same code as stage2_fit) + empirical frequency response (H = Pyu / Puu)
compared with the fitted model. Updates config/plant_model.yaml with a 'moving' section."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.signal import csd, savgol_filter, welch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import stage2_fit as sf  # noqa: E402

DT = sf.DT


def main():
    import glob
    cmdf = sorted(glob.glob(os.path.join(ROOT, "data", "ident", "chirp_*_cmd.csv")))[-1]
    tag = os.path.basename(cmdf).replace("_cmd.csv", "")
    cmd = np.genfromtxt(cmdf, delimiter=",", names=True)
    fb = np.genfromtxt(cmdf.replace("_cmd", "_fb"), delimiter=",", names=True)
    t0 = cmd["t_call"][0]
    t = np.arange(t0 - 0.5, fb["t"][-1], DT)
    idx = np.searchsorted(cmd["t_call"], t, side="right") - 1
    model = yaml.safe_load(open(os.path.join(ROOT, "config", "plant_model.yaml")))
    moving = {}
    fig, axs = plt.subplots(3, 2, figsize=(13, 9))
    for k, ax in enumerate(("x", "y")):
        u = np.where(idx >= 0, cmd["v" + ax][np.clip(idx, 0, None)], 0.0)
        v = savgol_filter(np.interp(t, fb["t"], fb[ax]), 41, 2, deriv=1, delta=DT)
        on = np.where(np.abs(u) > 0)[0]
        mask = np.zeros(len(t), bool)
        mask[on[0]:on[-1] + 250] = True
        res, vm = sf.fit_axis(t, u, v, mask)
        # frequency response on the active segment
        seg = slice(on[0], on[-1])
        fs = 1 / DT
        f, Puu = welch(u[seg], fs, nperseg=int(4 / DT))
        _, Pyu = csd(u[seg], v[seg], fs, nperseg=int(4 / DT))
        _, Pyy = welch(v[seg], fs, nperseg=int(4 / DT))
        coh = np.abs(Pyu) ** 2 / (Puu * Pyy)
        H = Pyu / Puu
        band = (f >= 0.25) & (f <= 2.0) & (coh > 0.8)
        w = 2 * np.pi * f[band]
        ph = np.unwrap(np.angle(H[band]))
        # effective delay from phase: phase = -atan(w tau) - w L  -> L_eff for a pure-delay view
        Lpure = float(np.polyfit(w, -ph, 1)[0])
        res["pure_delay_equiv_s"] = Lpure
        res["freq_band_hz"] = [0.25, 2.0]
        moving[ax] = res
        print(f"axis {ax} (moving): tau {res['tau']*1000:.1f} ms, L {res['L']*1000:.1f} ms, K {res['K']:.3f}, "
              f"rms {res['rms_mm_s']:.2f} mm/s, R^2 {res['r2']:.4f}; phase slope -> pure delay {Lpure*1000:.0f} ms "
              f"(model tau+L = {(res['tau']+res['L'])*1000:.0f} ms)")
        # plots
        tt = t - t0
        a0 = axs[0, k]
        sl = slice(on[0], on[0] + int(8 / DT))
        a0.plot(tt[sl], u[sl] * 100, "k--", lw=1, label="command")
        a0.plot(tt[sl], v[sl] * 100, color="#1565c0", lw=1, label="measured")
        a0.plot(tt[sl], vm[sl] * 100, color="#d84315", lw=1, label="model")
        a0.set_title(f"axis {ax}: chirp, first 8 s"); a0.set_ylabel("v [cm/s]"); a0.legend(fontsize=8); a0.grid(alpha=.3)
        wf = 2 * np.pi * f[band]
        Hm = res["K"] * np.exp(-1j * wf * res["L"]) / (1 + 1j * wf * res["tau"])
        axs[1, k].plot(f[band], 20 * np.log10(np.abs(H[band])), "o", ms=3, color="#1565c0", label="measured")
        axs[1, k].plot(f[band], 20 * np.log10(np.abs(Hm)), color="#d84315", label="model")
        axs[1, k].set_ylabel("gain [dB]"); axs[1, k].grid(alpha=.3); axs[1, k].legend(fontsize=8)
        axs[2, k].plot(f[band], np.degrees(ph), "o", ms=3, color="#1565c0", label="measured")
        axs[2, k].plot(f[band], np.degrees(np.unwrap(np.angle(Hm))), color="#d84315", label="model")
        axs[2, k].set_ylabel("phase [deg]"); axs[2, k].set_xlabel("frequency [Hz]"); axs[2, k].grid(alpha=.3)
        axs[2, k].legend(fontsize=8)
    fig.tight_layout()
    png = os.path.join(ROOT, "data", "ident", "plots", f"{tag}_fit.png")
    fig.savefig(png, dpi=110)
    model["moving"] = {"source": tag, **moving}
    with open(os.path.join(ROOT, "config", "plant_model.yaml"), "w") as f_:
        yaml.safe_dump(model, f_, sort_keys=False)
    print("saved", png)


if __name__ == "__main__":
    main()
