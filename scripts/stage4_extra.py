#!/usr/bin/env python3
"""Stage 4 follow-up checks (simulation only):
 (a) LQR designed with vs without the dead time, over e_max, nominal and perturbed plants
     (L+30 ms / L+60 ms, tau x1.5, K x0.9) -> where does modelling the delay matter?
 (b) P baseline: wider Kp sweep, nominal + perturbed
 (c) recorded hand trajectory (stage 3) slowed to median ~3 and ~6 cm/s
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import stage4_design as s4  # noqa: E402
from robt615 import trajectories as tr  # noqa: E402
from robt615.control import LQRTracker, PTracker  # noqa: E402
from robt615.sim import SimCfg, metrics, simulate  # noqa: E402


def plants(pm):
    nom = {k: (pm[k]["tau"], pm[k]["K"], pm[k]["L"]) for k in ("x", "y")}
    p30 = {k: (pm[k]["tau"] * 1.5, pm[k]["K"] * 0.9, pm[k]["L"] + 0.03) for k in ("x", "y")}
    p60 = {k: (pm[k]["tau"] * 1.5, pm[k]["K"] * 0.9, pm[k]["L"] + 0.06) for k in ("x", "y")}
    return {"nominal": nom, "L+30ms": p30, "L+60ms": p60}


def osc(r, t0=1.0):
    """oscillation indicator: RMS command roughness [cm/s^2]"""
    u = r["u"][r["tk"] >= t0]
    return float(np.sqrt(np.mean(np.sum(np.diff(u, axis=0) ** 2, axis=1))) / 0.025 * 100)


def main():
    models, _, _, kf = s4.setup()
    pm = yaml.safe_load(open(os.path.join(ROOT, "config", "plant_model.yaml")))["moving"]
    P = plants(pm)
    print("(a) delay in the LQR model or not  [med circle RMS mm / roughness cm/s^2 | step overshoot mm]")
    resA = []
    for emax in (1, 2, 3, 5):
        qe, qw, r = s4.weights(emax, 0.0)
        line = f"e_max {emax:2d} mm:"
        for tag, dL in (("delay", None), ("no-delay", {"x": 0.0, "y": 0.0})):
            for pn, pl in P.items():
                mk = lambda vmax, dL=dL: LQRTracker(models, s4.TS, qe, qw, r, vmax, design_L=dL)
                m, rr = s4.run(mk, "med_circle", pl, kf)
                ms, _ = s4.run(mk, "step", pl, kf)
                resA.append((emax, tag, pn, m["rms_mm"], osc(rr), ms["overshoot_mm"]))
                line += f"  {tag}/{pn}: {m['rms_mm']:5.1f}/{osc(rr):4.0f}|{ms['overshoot_mm']:4.1f}"
        print(line, flush=True)
    print("\n(b) P baseline Kp sweep  [med circle RMS mm, roughness | step overshoot mm]  nominal / L+30ms / L+60ms")
    resB = []
    for kp in (2, 4, 6, 8, 10, 12, 15):
        line = f"Kp {kp:4.1f}:"
        for pn, pl in P.items():
            mk = lambda vmax, kp=kp: PTracker(kp, vmax)
            m, rr = s4.run(mk, "med_circle", pl, kf, "raw")
            ms, _ = s4.run(mk, "step", pl, kf, "raw")
            resB.append((kp, pn, m["rms_mm"], osc(rr), ms["overshoot_mm"]))
            line += f"  {pn}: {m['rms_mm']:5.1f}, {osc(rr):4.0f} | {ms['overshoot_mm']:5.1f}"
        print(line, flush=True)

    print("\n(c) recorded hand motion (stage 3), slowed down")
    csvp = sorted(glob.glob(os.path.join(ROOT, "data", "kalman", "cube_*.csv")))[-1]
    d = np.genfromtxt(csvp, delimiter=",", names=True)
    t = d["t_frame"] - d["t_frame"][0]
    m_ = (d["seen"] > 0) & (t > 8) & (t < 54)
    sp = np.hypot(np.diff(d["x"][m_]), np.diff(d["y"][m_])) / np.diff(t[m_])
    med = float(np.median(sp))
    lqr_cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "lqr.yaml")))
    w = lqr_cfg["weights"]
    kpP = lqr_cfg["P_baseline_kp"]
    for target, vmax in ((0.03, 0.05), (0.06, 0.08)):
        scale = med / target
        f, T = tr.replay(csvp, time_scale=scale)
        cfg = SimCfg(Ts=s4.TS, plant=P["nominal"], kf=kf)
        print(f"  median speed {target*100:.0f} cm/s (time x{scale:.2f}, {T:.0f} s, vmax {vmax*100:.0f} cm/s):")
        for name, mk, mode in (("LQR+KF", lambda: LQRTracker(models, s4.TS, w["Q_e"], w["Q_w"], w["R"], vmax), "kf"),
                               ("LQR raw", lambda: LQRTracker(models, s4.TS, w["Q_e"], w["Q_w"], w["R"], vmax), "raw"),
                               (f"P raw Kp={kpP}", lambda: PTracker(kpP, vmax), "raw")):
            rr = simulate(mk(), f, T, cfg, mode)
            mm = metrics(rr)
            print(f"     {name:14s} RMS {mm['rms_mm']:5.2f} mm, max {mm['max_mm']:5.1f}, lag {mm['lag_ms']:4.0f} ms, "
                  f"|u| rms {mm['u_rms_cm_s']:.1f} cm/s, saturated {mm['sat_pct']:.0f}%")

    # plot (a)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for tag, ls in (("delay", "-"), ("no-delay", "--")):
        for pn, col in (("nominal", "#1565c0"), ("L+30ms", "#ef6c00"), ("L+60ms", "#c62828")):
            rr = [x for x in resA if x[1] == tag and x[2] == pn]
            ax[0].plot([x[0] for x in rr], [x[3] for x in rr], ls, marker="o", color=col, label=f"{tag}, {pn}")
            ax[1].plot([x[0] for x in rr], [x[4] for x in rr], ls, marker="o", color=col, label=f"{tag}, {pn}")
    ax[0].set_xlabel("e_max [mm]"); ax[0].set_ylabel("RMS error, 6 cm/s circle [mm]"); ax[0].grid(alpha=.3)
    ax[1].set_xlabel("e_max [mm]"); ax[1].set_ylabel("command roughness [cm/s²]"); ax[1].grid(alpha=.3)
    ax[0].legend(fontsize=7); ax[0].set_title("LQR with vs without dead time in the model")
    fig.tight_layout(); fig.savefig(os.path.join(s4.OUT, "stage4_delay_model.png"), dpi=110)
    print("saved data/sim/stage4_delay_model.png")


if __name__ == "__main__":
    main()
