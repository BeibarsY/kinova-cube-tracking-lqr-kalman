#!/usr/bin/env python3
"""Stage 4: discrete LQR (dead time + tau in the model), Q/R study, closed-loop simulation with
velocity saturation. No robot.

Weights (Bryson): Q = diag(1/e_max^2, rho/w_max^2, 0...), R = 1/u_max^2, w_max = u_max = 5 cm/s.
Scenarios (cube): slow 3 cm/s (circle r=4 cm, line +-5 cm) with vmax 5 cm/s; medium 6 cm/s with
vmax 8 cm/s; step 8 cm with vmax 5 cm/s (saturation on purpose).
Robustness: true plant L+30 ms, tau x1.5, K x0.9.
Also: LQR designed WITHOUT the dead time, and the P baseline (Kp sweep).
Output: config/lqr.yaml, data/sim/stage4_*.csv/.png
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from robt615 import trajectories as tr  # noqa: E402
from robt615.control import AxisModel, LQRTracker, PTracker, augmented, dlqr  # noqa: E402
from robt615.sim import SimCfg, metrics, simulate  # noqa: E402

TS = 0.025
WMAX = UMAX = 0.05
EMAX_MM = [1, 2, 3, 5, 8, 12, 20]
RHOS = [0.0, 1.0]
OUT = os.path.join(ROOT, "data", "sim")


def setup():
    pm = yaml.safe_load(open(os.path.join(ROOT, "config", "plant_model.yaml")))["moving"]
    kfc = yaml.safe_load(open(os.path.join(ROOT, "config", "kalman.yaml")))
    models = {k: AxisModel(pm[k]["tau"], pm[k]["K"], pm[k]["L"]) for k in ("x", "y")}
    nominal = {k: (pm[k]["tau"], pm[k]["K"], pm[k]["L"]) for k in ("x", "y")}
    perturbed = {k: (pm[k]["tau"] * 1.5, pm[k]["K"] * 0.9, pm[k]["L"] + 0.03) for k in ("x", "y")}
    kf = {"q": kfc["q_m2_s3"], "r_xy": kfc["r_xy_m"]}
    return models, nominal, perturbed, kf


SCEN = {
    "slow_circle": (lambda: tr.circle(0.03), 16.0, 0.05, False),
    "slow_line": (lambda: tr.line(0.03), 16.0, 0.05, False),
    "med_circle": (lambda: tr.circle(0.06), 12.0, 0.08, False),
    "med_line": (lambda: tr.line(0.06), 12.0, 0.08, False),
    "step": (lambda: tr.step(0.08), 6.0, 0.05, True),
}


def weights(emax_mm, rho):
    return 1.0 / (emax_mm / 1000) ** 2, rho / WMAX ** 2, 1.0 / UMAX ** 2


def run(make_ctrl, scen, plant, kf, mode="kf", seed=0):
    f, T, vmax, is_step = SCEN[scen]
    cfg = SimCfg(Ts=TS, plant=plant, kf=kf, seed=seed)
    r = simulate(make_ctrl(vmax), f(), T, cfg, mode)
    return metrics(r, t0=1.0, step=is_step), r


def cl_poles(models, qe, qw, r):
    out = {}
    for k in ("x", "y"):
        m = models[k]
        Aa, Ba, _ = augmented(m.tau, m.K, m.L, TS)
        Q = np.zeros_like(Aa); Q[0, 0], Q[1, 1] = qe, qw
        G, _ = dlqr(Aa, Ba, Q, np.array([[r]]))
        ev = np.linalg.eigvals(Aa - Ba @ G)
        out[k] = ev
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    models, nominal, perturbed, kf = setup()
    rows = []
    print("LQR + KF, Q/R sweep (nominal plant / perturbed plant)")
    print(f"{'emax':>5} {'rho':>4} | {'slowC':>6} {'slowL':>6} {'medC':>6} {'medL':>6} {'step_set':>8} {'step_os':>7} "
          f"{'du_medC':>7} | {'pert_medC':>9} {'pert_step_os':>12} | {'|pole|max':>9}")
    for emax in EMAX_MM:
        for rho in RHOS:
            qe, qw, r = weights(emax, rho)
            mk = lambda vmax, qe=qe, qw=qw, r=r: LQRTracker(models, TS, qe, qw, r, vmax)
            res = {s: run(mk, s, nominal, kf)[0] for s in SCEN}
            pert = {s: run(mk, s, perturbed, kf)[0] for s in ("med_circle", "step")}
            poles = cl_poles(models, qe, qw, r)
            pmax = max(np.abs(poles["x"]).max(), np.abs(poles["y"]).max())
            row = {"emax_mm": emax, "rho": rho, "pole_max": float(pmax)}
            for s, m in res.items():
                for k_, v_ in m.items():
                    row[f"{s}.{k_}"] = v_
            for s, m in pert.items():
                for k_, v_ in m.items():
                    row[f"pert_{s}.{k_}"] = v_
            rows.append(row)
            print(f"{emax:5.0f} {rho:4.1f} | {res['slow_circle']['rms_mm']:6.2f} {res['slow_line']['rms_mm']:6.2f} "
                  f"{res['med_circle']['rms_mm']:6.2f} {res['med_line']['rms_mm']:6.2f} {res['step']['settle_s']:8.2f} "
                  f"{res['step']['overshoot_mm']:7.1f} {res['med_circle']['du_rms_cm_s2']:7.1f} | "
                  f"{pert['med_circle']['rms_mm']:9.2f} {pert['step']['overshoot_mm']:12.1f} | {pmax:9.3f}", flush=True)
    with open(os.path.join(OUT, "stage4_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # choice: minimise slow+medium RMS (nominal + perturbed), with step overshoot <= 10 mm
    # in the perturbed plant and du not more than 2x the smoothest design
    du_min = min(r_["med_circle.du_rms_cm_s2"] for r_ in rows)
    ok = [r_ for r_ in rows if r_["pert_step.overshoot_mm"] <= 10.0 and r_["med_circle.du_rms_cm_s2"] <= 2.5 * du_min]
    score = lambda r_: (r_["slow_circle.rms_mm"] + r_["slow_line.rms_mm"] + r_["med_circle.rms_mm"]
                        + r_["med_line.rms_mm"] + r_["pert_med_circle.rms_mm"])
    best = min(ok or rows, key=score)
    emax, rho = best["emax_mm"], best["rho"]
    qe, qw, r = weights(emax, rho)
    print(f"\nCHOSEN: e_max = {emax} mm, rho = {rho}  (Q = diag({qe:.3g}, {qw:.3g}), R = {r:.3g})")
    G = {k: LQRTracker(models, TS, qe, qw, r, 0.05).ax[k].G.ravel().tolist() for k in ("x", "y")}
    poles = cl_poles(models, qe, qw, r)
    for k in ("x", "y"):
        print(f"  axis {k}: G = {np.round(G[k], 3).tolist()}  closed-loop poles {np.round(poles[k], 3).tolist()}")

    # comparisons on the chosen weights
    print("\nComparison (nominal plant, chosen weights):")
    print(f"{'controller':26s} " + " ".join(f"{s:>11s}" for s in SCEN))
    cmp_rows = {}
    variants = [
        ("LQR+KF (delay model)", lambda vmax: LQRTracker(models, TS, qe, qw, r, vmax), "kf"),
        ("LQR raw (delay model)", lambda vmax: LQRTracker(models, TS, qe, qw, r, vmax), "raw"),
        ("LQR+KF, no delay in model", lambda vmax: LQRTracker(models, TS, qe, qw, r, vmax, design_L={"x": 0.0, "y": 0.0}), "kf"),
        ("LQR+KF, no feedforward", lambda vmax: LQRTracker(models, TS, qe, qw, r, vmax, use_ff=False), "kf"),
    ]
    # P baseline: pick Kp
    best_kp, best_s = None, np.inf
    for kp in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0]:
        s = sum(run(lambda vmax, kp=kp: PTracker(kp, vmax), sc, nominal, kf, "raw")[0]["rms_mm"]
                for sc in ("slow_circle", "med_circle"))
        st = run(lambda vmax, kp=kp: PTracker(kp, vmax), "step", perturbed, kf, "raw")[0]
        if st["overshoot_mm"] <= 10 and s < best_s:
            best_kp, best_s = kp, s
    print(f"(P baseline: Kp = {best_kp} 1/s chosen by the same overshoot rule)")
    variants.append((f"P raw (Kp={best_kp})", lambda vmax: PTracker(best_kp, vmax), "raw"))
    traces = {}
    for name, mk, mode in variants:
        res = {}
        for s in SCEN:
            m, rr = run(mk, s, nominal, kf, mode)
            res[s] = m
            traces[(name, s)] = rr
        cmp_rows[name] = res
        print(f"{name:26s} " + " ".join(f"{res[s]['rms_mm']:7.2f} mm" for s in SCEN))
    print(f"{'':26s} " + " ".join(f"{'lag':>11s}" for s in SCEN))
    for name in cmp_rows:
        print(f"{name:26s} " + " ".join(f"{cmp_rows[name][s]['lag_ms']:8.0f} ms" for s in SCEN))

    # ---- plots ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for rho_ in RHOS:
        rr = [r_ for r_ in rows if r_["rho"] == rho_]
        ax[0].plot([r_["med_circle.du_rms_cm_s2"] for r_ in rr], [r_["med_circle.rms_mm"] for r_ in rr], "o-",
                   label=f"rho={rho_:g} nominal")
        ax[0].plot([r_["med_circle.du_rms_cm_s2"] for r_ in rr], [r_["pert_med_circle.rms_mm"] for r_ in rr], "x--",
                   label=f"rho={rho_:g} perturbed plant")
        for r_ in rr:
            ax[0].annotate(f"{r_['emax_mm']:g}", (r_["med_circle.du_rms_cm_s2"], r_["med_circle.rms_mm"]), fontsize=7)
        ax[1].plot([r_["emax_mm"] for r_ in rr], [r_["step.settle_s"] for r_ in rr], "o-", label=f"settle, rho={rho_:g}")
        ax[1].plot([r_["emax_mm"] for r_ in rr], [r_["pert_step.overshoot_mm"] / 10 for r_ in rr], "x--",
                   label=f"overshoot/10 mm (perturbed), rho={rho_:g}")
    ax[0].set_xlabel("command roughness RMS |du|/Ts [cm/s²]"); ax[0].set_ylabel("RMS error, 6 cm/s circle [mm]")
    ax[0].set_title("Q/R trade-off (labels: e_max mm)"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7)
    ax[1].set_xscale("log"); ax[1].set_xlabel("e_max [mm]"); ax[1].set_title("8 cm step, vmax 5 cm/s")
    ax[1].grid(alpha=.3, which="both"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage4_tradeoff.png"), dpi=110)

    fig, axs = plt.subplots(3, 2, figsize=(14, 10))
    for i, s in enumerate(("slow_circle", "med_line", "step")):
        for name, col in (("LQR+KF (delay model)", "#1565c0"), ("LQR raw (delay model)", "#2e7d32"),
                          (f"P raw (Kp={best_kp})", "#d84315")):
            rr = traces[(name, s)]
            axs[i, 0].plot(rr["t"], rr["p"][:, 0] * 100, color=col, lw=1, label=name)
            axs[i, 1].plot(rr["t"], np.linalg.norm(rr["p"] - rr["c"], axis=1) * 1000, color=col, lw=1, label=name)
        axs[i, 0].plot(rr["t"], rr["c"][:, 0] * 100, "k--", lw=1, label="cube")
        axs[i, 0].set_ylabel(f"{s}: x [cm]"); axs[i, 1].set_ylabel("|error| [mm]")
        axs[i, 0].grid(alpha=.3); axs[i, 1].grid(alpha=.3)
    axs[0, 0].legend(fontsize=7); axs[2, 0].set_xlabel("t [s]"); axs[2, 1].set_xlabel("t [s]")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage4_time.png"), dpi=110)

    cfg = {"Ts": TS, "weights": {"e_max_mm": emax, "rho": rho, "w_max": WMAX, "u_max": UMAX,
                                 "Q_e": qe, "Q_w": qw, "R": r},
           "gain": G, "closed_loop_poles": {k: [str(np.round(p, 4)) for p in poles[k]] for k in ("x", "y")},
           "vmax_first_runs": 0.05, "vmax_max": 0.08, "P_baseline_kp": best_kp,
           "sim_results_nominal": cmp_rows,
           "note": "plant = stage-2 'moving' FOPDT; sim includes camera latency/noise, KF, 5-10 Hz ripple, "
                   "100 ms start-from-rest delay, |u| saturation"}
    with open(os.path.join(ROOT, "config", "lqr.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print("saved config/lqr.yaml, data/sim/stage4_*.png/csv")


if __name__ == "__main__":
    main()
