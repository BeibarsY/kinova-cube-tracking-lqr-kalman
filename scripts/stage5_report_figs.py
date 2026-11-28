#!/usr/bin/env python3
"""Final stage-5 figures + summary table (programmed-cube series on the real robot).

  data/media/final/table_stage5.md   mean +- std over repetitions, per mode x controller
  data/media/final/fig1_rms.png      RMS error per controller and mode (bars + individual runs)
  data/media/final/fig2_circle6.png  example: gripper x(t), y(t) vs true cube, 6 cm/s circle
  data/media/final/fig3_step.png     error after an 8 cm jump (mean over all jumps of all runs)
  data/media/final/fig4_tradeoff.png accuracy vs command roughness
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import stage5_analyze as sa  # noqa: E402

OUT = os.path.join(ROOT, "data", "media", "final")
CTRL = ["p_raw", "lqr_raw", "lqr_kf"]
NAME = {"p_raw": "P (raw)", "lqr_raw": "LQR (raw)", "lqr_kf": "LQR + Kalman"}
COL = {"p_raw": "#d84315", "lqr_raw": "#2e7d32", "lqr_kf": "#1565c0"}
MODES = {"circle3": "circle 3 cm/s (limit 5)", "circle6": "circle 6 cm/s (limit 8)", "step8": "8 cm jumps (limit 5)"}


def runs():
    ds = sorted(d for d in glob.glob(os.path.join(ROOT, "data", "runs", "*_s5_*")) if os.path.exists(os.path.join(d, "meta.yaml")))
    out = []
    for d in ds:
        m = sa.run_metrics(d)
        m["dir"] = d
        out.append(m)
    return out


def series(d):
    rows = [x for x in csv.DictReader(open(os.path.join(d, "control.csv"))) if x["state"] in ("RUN", "LOST")]
    f = lambda k: np.array([float(x[k]) for x in rows])
    return f("t_run"), np.c_[f("px"), f("py")], np.c_[f("true_cx"), f("true_cy")], np.c_[f("vx"), f("vy")]


def main():
    os.makedirs(OUT, exist_ok=True)
    R = runs()
    # ---- table
    lines = ["| mode | controller | n | RMS error [mm] | lag [ms] | settle [s] | overshoot [mm] | |u| RMS [cm/s] | roughness [cm/s²] | saturated [%] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    ms = lambda v: f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}" if len(v) > 1 else (f"{v[0]:.2f}" if len(v) else "–")
    for mode in MODES:
        for c in CTRL:
            rr = [r for r in R if r["vcube"] == mode and r["controller"] == c]
            if not rr:
                continue
            g = lambda k: np.array([r.get(k, np.nan) for r in rr], float)
            lines.append(f"| {MODES[mode]} | {NAME[c]} | {len(rr)} | {ms(g('rms_mm'))} | "
                         f"{ms(g('lag_ms')) if mode != 'step8' else '–'} | {ms(g('settle_s')) if mode == 'step8' else '–'} | "
                         f"{ms(g('overshoot_mm')) if mode == 'step8' else '–'} | {ms(g('u_rms_cm_s'))} | {ms(g('rough_cm_s2'))} | {ms(g('sat_pct'))} |")
    lost = sum(r["lost_ticks"] for r in R); faults = sum(1 for r in R if r["fault"])
    lines += ["", f"{len(R)} runs, faults: {faults}, lost-cube ticks: {lost}. Programmed cube with synthetic camera "
              "measurements (46 fps, 18 ms latency, noise + glitches) on the real Gen3 Lite; error vs the TRUE cube position."]
    open(os.path.join(OUT, "table_stage5.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- fig1: RMS bars + points
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for i, mode in enumerate(MODES):
        for j, c in enumerate(CTRL):
            v = [r["rms_mm"] for r in R if r["vcube"] == mode and r["controller"] == c]
            if not v:
                continue
            ax[i].bar(j, np.mean(v), color=COL[c], alpha=.35, width=.6)
            ax[i].errorbar(j, np.mean(v), yerr=np.std(v), color="k", capsize=4)
            ax[i].plot(np.full(len(v), j) + np.linspace(-.12, .12, len(v)), v, "o", color=COL[c], ms=4)
        ax[i].set_xticks(range(3)); ax[i].set_xticklabels([NAME[c] for c in CTRL])
        ax[i].set_title(MODES[mode]); ax[i].set_ylabel("RMS error [mm]"); ax[i].grid(alpha=.3, axis="y")
    fig.suptitle("Tracking error on the real robot (programmed cube, mean ± std, dots = runs)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_rms.png"), dpi=130); plt.close(fig)

    # ---- fig2: circle6 example (first rep of each controller)
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for c in CTRL:
        rr = sorted([r for r in R if r["vcube"] == "circle6" and r["controller"] == c], key=lambda r: r["dir"])
        if not rr:
            continue
        t, P, C, _ = series(rr[0]["dir"])
        for k in (0, 1):
            ax[k].plot(t, P[:, k] * 100, color=COL[c], lw=1.2, label=NAME[c] if k == 0 else None)
    ax[0].plot(t, C[:, 0] * 100, "k--", lw=1, label="cube (true)"); ax[1].plot(t, C[:, 1] * 100, "k--", lw=1)
    ax[0].set_ylabel("x [cm]"); ax[1].set_ylabel("y [cm]"); ax[1].set_xlabel("t [s]")
    ax[0].set_xlim(2, 12); ax[0].legend(fontsize=8, ncol=4); [a.grid(alpha=.3) for a in ax]
    ax[0].set_title("6 cm/s circle: P lags ~200 ms, LQR with velocity feed-forward ~50 ms")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_circle6.png"), dpi=130); plt.close(fig)

    # ---- fig3: step response (error after jump start, averaged)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tau = np.arange(0, 3.9, 0.025)
    for c in CTRL:
        curves = []
        for r in [r for r in R if r["vcube"] == "step8" and r["controller"] == c]:
            t, P, C, _ = series(r["dir"])
            e = np.linalg.norm(P - C, axis=1) * 1000
            for tj in np.arange(2.0, t[-1] - 3.9, 4.0):
                curves.append(np.interp(tj + tau, t, e))
        if curves:
            cv = np.array(curves)
            ax.plot(tau, cv.mean(0), color=COL[c], lw=1.8, label=f"{NAME[c]} ({len(curves)} jumps)")
            ax.fill_between(tau, cv.min(0), cv.max(0), color=COL[c], alpha=.12)
    ax.axhline(5, color="k", ls=":", lw=1); ax.text(3.0, 6, "5 mm", fontsize=8)
    ax.set_xlabel("time after jump start [s]"); ax.set_ylabel("|gripper - cube| [mm]")
    ax.set_title("8 cm jump, speed limit 5 cm/s: all controllers saturate; LQR has no overshoot")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_step.png"), dpi=130); plt.close(fig)

    # ---- fig4: accuracy vs roughness
    fig, ax = plt.subplots(figsize=(7, 4.5))
    mk = {"circle3": "o", "circle6": "s", "step8": "^"}
    for r in R:
        if r["vcube"] == "step8":
            continue
        ax.plot(r["rough_cm_s2"], r["rms_mm"], mk[r["vcube"]], color=COL[r["controller"]], ms=6, alpha=.8)
    for c in CTRL:
        ax.plot([], [], "o", color=COL[c], label=NAME[c])
    for k in ("circle3", "circle6"):
        ax.plot([], [], mk[k], color="gray", label=MODES[k])
    ax.set_xlabel("command roughness RMS |Δu|/Ts [cm/s²]"); ax.set_ylabel("RMS error [mm]")
    ax.set_title("Accuracy vs control effort: Kalman halves the roughness of raw LQR")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_tradeoff.png"), dpi=130); plt.close(fig)
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
