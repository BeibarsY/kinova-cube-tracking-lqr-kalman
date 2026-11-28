#!/usr/bin/env python3
"""Report/presentation media from logged runs (no robot): top-down animation of gripper vs cube.

For runs with a REAL cube the camera video was not recorded yet, so the animation is rebuilt
from the logs (cube = Kalman/raw estimate used by the controller, gripper = encoder pose). The
video is labelled as a reconstruction.

Usage: make_log_animations.py --runs <dir> [<dir> ...] --titles "P" "LQR raw" "LQR+KF" --out <name>
Output: data/media/<name>.mp4 (panels side by side, real time, 15 fps) + <name>.png (full paths)
"""
from __future__ import annotations

import argparse
import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 15
TRAIL_S = 3.0


def load(d):
    rows = [x for x in csv.DictReader(open(os.path.join(d, "control.csv"))) if x["state"] in ("RUN", "LOST")]
    f = lambda k: np.array([float(x[k]) for x in rows])
    meta = yaml.safe_load(open(os.path.join(d, "meta.yaml")))
    true = "true_cx" in rows[0] and np.isfinite(f("true_cx")).any()
    c = np.c_[f("true_cx"), f("true_cy")] if true else np.c_[f("cx"), f("cy")]
    return {"t": f("t_run"), "p": np.c_[f("px"), f("py")], "c": c, "meta": meta, "true": true,
            "u": np.c_[f("vx"), f("vy")]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--titles", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=30.0)
    a = ap.parse_args()
    R = [load(d) for d in a.runs]
    n = len(R)
    allxy = np.vstack([np.r_[r["p"], r["c"]][np.isfinite(np.r_[r["p"], r["c"]]).all(1)] for r in R])
    lo, hi = allxy.min(0) - 0.01, allxy.max(0) + 0.01
    span = max(hi - lo)
    mid = (lo + hi) / 2
    lo, hi = mid - span / 2, mid + span / 2
    outdir = os.path.join(ROOT, "data", "media")
    os.makedirs(outdir, exist_ok=True)

    def errs(r):
        return np.linalg.norm(r["p"] - r["c"], axis=1) * 1000

    # static figure: full paths + error vs time
    fig, ax = plt.subplots(2, n, figsize=(5.2 * n, 9), gridspec_kw={"height_ratios": [3, 1.2]})
    for i, r in enumerate(R):
        m = (r["t"] >= a.t0) & (r["t"] <= a.t1)
        ax[0, i].plot(r["c"][m, 1] * 100, r["c"][m, 0] * 100, color="#d84315", lw=1.5, label="cube" + (" (true)" if r["true"] else " (estimate)"))
        ax[0, i].plot(r["p"][m, 1] * 100, r["p"][m, 0] * 100, color="#1565c0", lw=1.2, label="gripper")
        ax[0, i].set_xlim(hi[1] * 100, lo[1] * 100); ax[0, i].set_ylim(lo[0] * 100, hi[0] * 100)
        ax[0, i].set_aspect("equal"); ax[0, i].grid(alpha=.3)
        ax[0, i].set_xlabel("y [cm] (robot base frame)"); ax[0, i].set_ylabel("x [cm]")
        e = errs(r)
        ax[0, i].set_title(f"{a.titles[i]}\nRMS error {np.sqrt(np.nanmean(e[m & (r['t'] > 5)]**2)):.1f} mm (t > 5 s)")
        ax[0, i].legend(fontsize=8, loc="upper right")
        ax[1, i].plot(r["t"][m], e[m], color="#6a1b9a", lw=1)
        ax[1, i].set_xlabel("t [s]"); ax[1, i].set_ylabel("|gripper - cube| [mm]"); ax[1, i].grid(alpha=.3)
        ax[1, i].set_ylim(0, min(60, np.nanpercentile(e[m], 99) * 1.3))
    fig.suptitle("Gen3 Lite tracking a hand-moved red cube (from logs; top view)" if not R[0]["true"] else
                 "Gen3 Lite tracking a programmed cube (top view)")
    fig.tight_layout()
    png = os.path.join(outdir, a.out + ".png")
    fig.savefig(png, dpi=120)
    plt.close(fig)

    # animation
    fig, ax = plt.subplots(1, n, figsize=(5.0 * n, 5.6), dpi=80)
    ax = np.atleast_1d(ax)
    arts = []
    for i, r in enumerate(R):
        ax[i].set_xlim(hi[1] * 100, lo[1] * 100); ax[i].set_ylim(lo[0] * 100, hi[0] * 100)
        ax[i].set_aspect("equal"); ax[i].grid(alpha=.3); ax[i].set_title(a.titles[i])
        ax[i].set_xlabel("y [cm]"); ax[i].set_ylabel("x [cm]")
        tc, = ax[i].plot([], [], color="#d84315", lw=1.5, alpha=.6)
        tp, = ax[i].plot([], [], color="#1565c0", lw=1.2, alpha=.6)
        mc, = ax[i].plot([], [], "s", color="#d84315", ms=12, label="cube")
        mp, = ax[i].plot([], [], "x", color="#1565c0", ms=14, mew=3, label="gripper")
        tx = ax[i].text(0.03, 0.03, "", transform=ax[i].transAxes, fontsize=11,
                        bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
        ax[i].legend(fontsize=8, loc="upper right")
        arts.append((tc, tp, mc, mp, tx))
    fig.suptitle("reconstructed from logs (encoders + camera estimate), real time" if not R[0]["true"] else
                 "programmed cube on the real robot, real time")
    fig.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    vw = cv2.VideoWriter(os.path.join(outdir, a.out + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for tt in np.arange(a.t0, a.t1, 1.0 / FPS):
        for i, r in enumerate(R):
            tc, tp, mc, mp, tx = arts[i]
            m = (r["t"] <= tt) & (r["t"] >= tt - TRAIL_S)
            k = min(np.searchsorted(r["t"], tt), len(r["t"]) - 1)
            tc.set_data(r["c"][m, 1] * 100, r["c"][m, 0] * 100)
            tp.set_data(r["p"][m, 1] * 100, r["p"][m, 0] * 100)
            mc.set_data([r["c"][k, 1] * 100], [r["c"][k, 0] * 100])
            mp.set_data([r["p"][k, 1] * 100], [r["p"][k, 0] * 100])
            e = np.linalg.norm(r["p"][k] - r["c"][k]) * 1000
            tx.set_text(f"t {tt:4.1f} s   error {e:5.1f} mm   |u| {np.hypot(*r['u'][k])*100:3.1f} cm/s")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    vw.release()
    print("saved", png, os.path.join(outdir, a.out + ".mp4"))


if __name__ == "__main__":
    main()
