#!/usr/bin/env python3
"""Simulation vs real robot for one logged real-cube run (no robot needed).

The cube path recorded by the ZED in the run (accepted detections, capture time) is replayed
through the closed-loop simulator (robt615/sim.py: camera fps/latency/noise, same controller and
gains as the run, identified FOPDT plant). Simulated from the real start pose over the first
continuous tracking segment (RUN/LOST until the first STOPPED/DONE).

Output data/media/sim_vs_real/<run>.png (paths side by side + error vs time) and
<run>.mp4 (top view: simulation | real robot | ZED camera, real time, 15 fps).

    sim_vs_real.py <run_dir> [<run_dir> ...] [--title "P (Kp 6)"] [--no-video]
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from robt615.control import AxisModel, LQRTracker, PTracker  # noqa: E402
from robt615.sim import SimCfg, simulate  # noqa: E402

TS = 0.025
FPS = 15
TRAIL_S = 3.0
NAMES = {"p_raw": "P controller (raw camera)", "lqr_raw": "LQR (raw camera)", "lqr_kf": "LQR + Kalman filter"}
C_CUBE, C_GRIP = "#d84315", "#1565c0"


def cfg(name):
    return yaml.safe_load(open(os.path.join(ROOT, "config", name)))


def load_run(d):
    meta = yaml.safe_load(open(os.path.join(d, "meta.yaml")))
    rows = list(csv.DictReader(open(os.path.join(d, "control.csv"))))
    r0 = next(x for x in rows if float(x["t_run"]) >= 0)
    T0 = float(r0["t"]) - float(r0["t_run"])
    seg = []
    for x in rows:
        if float(x["t_run"]) < 0:
            continue
        if x["state"] not in ("RUN", "LOST"):
            break
        seg.append(x)
    f = lambda k: np.array([float(x[k]) if x[k] not in ("", "nan") else np.nan for x in seg])
    real = {"t": f("t_run"), "p": np.c_[f("px"), f("py")], "u": np.c_[f("vx"), f("vy")],
            "sat": f("sat"), "state": [x["state"] for x in seg]}
    vis = [x for x in csv.DictReader(open(os.path.join(d, "vision.csv"))) if x["kf_status"] in ("ok", "init")]
    tc = np.array([float(x["t_frame"]) for x in vis]) - meta.get("cam_latency", 0.013) - T0
    cxy = np.array([[float(x["x"]), float(x["y"])] for x in vis])
    return meta, T0, real, tc, cxy


def make_ctrl(meta):
    pm = cfg("plant_model.yaml")["moving"]
    models = {k: AxisModel(pm[k]["tau"], pm[k]["K"], pm[k]["L"]) for k in ("x", "y")}
    if meta["controller"] == "p_raw":
        return PTracker(meta["kp"], meta["vmax"]), "raw"
    qe, qw, r = 1 / (meta["emax"] / 1000) ** 2, meta["rho"] / 0.05 ** 2, 1 / 0.05 ** 2
    return LQRTracker(models, TS, qe, qw, r, meta["vmax"]), ("kf" if meta["controller"] == "lqr_kf" else "raw")


def run_sim(meta, real, tc, cxy, seed=0):
    pm = cfg("plant_model.yaml")["moving"]
    k = cfg("kalman.yaml")
    T = float(real["t"][-1])

    def traj(t):
        return np.array([np.interp(t, tc, cxy[:, 0]), np.interp(t, tc, cxy[:, 1])])

    sc = SimCfg(Ts=TS, plant={a: (pm[a]["tau"], pm[a]["K"], pm[a]["L"]) for a in ("x", "y")},
                kf={"q": k["q_m2_s3"], "r_xy": k["r_xy_m"]}, cam_latency=meta.get("cam_latency", 0.013),
                seed=seed)
    ctrl, mode = make_ctrl(meta)
    r = simulate(ctrl, traj, T, sc, mode, p0=real["p"][0])
    step = int(round(TS / 0.001))
    sim = {"t": r["t"][::step], "p": r["p"][::step], "c": r["c"][::step]}
    sim["u"] = r["u"][: len(sim["t"])]
    sim["sat"] = r["sat"][: len(sim["t"])]
    return sim, traj


def rms(e, t, t0=2.0):
    m = (t > t0) & np.isfinite(e)
    return float(np.sqrt(np.mean(e[m] ** 2)))


def combined(runs, png):
    """Columns = runs (methods); rows = simulation path, real path, error vs time."""
    R = []
    for d in runs:
        meta, T0, real, tc, cxy = load_run(d.rstrip("/"))
        sim, traj = run_sim(meta, real, tc, cxy)
        real["c"] = np.array([traj(t) for t in real["t"]])
        e_r = np.linalg.norm(real["p"] - real["c"], axis=1) * 1000
        e_s = np.linalg.norm(sim["p"] - sim["c"], axis=1) * 1000
        gain = f"Kp {meta['kp']:g}" if meta["controller"] == "p_raw" else f"e_max {meta['emax']:g} mm"
        R.append((meta, sim, real, e_s, e_r, gain))
    allxy = np.vstack([np.r_[x[1]["p"], x[2]["p"], x[2]["c"]] for x in R])
    allxy = allxy[np.isfinite(allxy).all(1)]
    lo, hi = allxy.min(0) - 0.005, allxy.max(0) + 0.005
    span, mid = max(hi - lo), (lo + hi) / 2
    lo, hi = mid - span / 2, mid + span / 2
    ymax = max(np.nanpercentile(np.r_[x[3], x[4]], 99.5) for x in R) * 1.1
    n = len(R)
    fig = plt.figure(figsize=(5.0 * n, 13.2))
    gs = fig.add_gridspec(3, n, height_ratios=[3, 3, 1.6], hspace=0.32, wspace=0.22)
    for i, (meta, sim, real, e_s, e_r, gain) in enumerate(R):
        for row, (Rr, e, lab) in enumerate(((sim, e_s, "Simulation"), (real, e_r, "Real robot"))):
            ax = fig.add_subplot(gs[row, i])
            ax.plot(Rr["c"][:, 1] * 100, Rr["c"][:, 0] * 100, color=C_CUBE, lw=1.3, label="cube (recorded path)")
            ax.plot(Rr["p"][:, 1] * 100, Rr["p"][:, 0] * 100, color=C_GRIP, lw=1.1, label="gripper")
            ax.set_xlim(hi[1] * 100, lo[1] * 100); ax.set_ylim(lo[0] * 100, hi[0] * 100)
            ax.set_aspect("equal"); ax.grid(alpha=.3)
            ax.set_xlabel("y [cm]"); ax.set_ylabel("x [cm]")
            head = f"{NAMES.get(meta['controller'], meta['controller'])}, {gain}\n" if row == 0 else ""
            ax.set_title(f"{head}{lab}: RMS error {rms(e, Rr['t']):.1f} mm", fontsize=12,
                         fontweight="bold" if row == 0 else "normal")
            if i == 0:
                ax.legend(fontsize=8, loc="upper right")
        ax = fig.add_subplot(gs[2, i])
        ax.plot(sim["t"], e_s, color="#6a1b9a", lw=1.0, label=f"simulation {rms(e_s, sim['t']):.1f} mm")
        ax.plot(real["t"], e_r, color="#2e7d32", lw=1.0, label=f"real robot {rms(e_r, real['t']):.1f} mm")
        ax.set_ylim(0, ymax); ax.set_xlabel("t [s]"); ax.grid(alpha=.3); ax.legend(fontsize=9, loc="upper right")
        if i == 0:
            ax.set_ylabel("|gripper - cube| [mm]")
    fig.suptitle("Simulation (identified model) vs real Gen3 Lite: same recorded cube path per method, "
                 "top view, vmax 5 cm/s", fontsize=14)
    fig.savefig(png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("saved", png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--combined", default=None, help="one figure with all runs as columns -> <name>.png")
    a = ap.parse_args()
    outdir = os.path.join(ROOT, "data", "media", "sim_vs_real")
    os.makedirs(outdir, exist_ok=True)
    if a.combined:
        combined(a.runs, os.path.join(outdir, a.combined + ".png"))
        return
    for d in a.runs:
        d = d.rstrip("/")
        name = os.path.basename(d)
        meta, T0, real, tc, cxy = load_run(d)
        sim, traj = run_sim(meta, real, tc, cxy)
        real["c"] = np.array([traj(t) for t in real["t"]])     # same cube reference for both
        e_r = np.linalg.norm(real["p"] - real["c"], axis=1) * 1000
        e_s = np.linalg.norm(sim["p"] - sim["c"], axis=1) * 1000
        title = NAMES.get(meta["controller"], meta["controller"])
        gain = f"Kp {meta['kp']:g}" if meta["controller"] == "p_raw" else f"e_max {meta['emax']:g} mm"
        sp = np.hypot(*np.diff(cxy[(tc > 0) & (tc < real["t"][-1])], axis=0).T) / np.diff(tc[(tc > 0) & (tc < real["t"][-1])])
        stats = (f"{name}: {title}, {gain}, vmax {meta['vmax']*100:.0f} cm/s, segment {real['t'][-1]:.1f} s, "
                 f"cube speed median {np.median(sp)*100:.1f} cm/s\n"
                 f"  RMS error (t>2 s): simulation {rms(e_s, sim['t']):.1f} mm, real robot {rms(e_r, real['t']):.1f} mm; "
                 f"saturated: sim {100*np.mean(sim['sat']):.0f}%, real {100*np.nanmean(real['sat']):.0f}%")
        print(stats)
        with open(os.path.join(outdir, name + ".txt"), "w") as fh:
            fh.write(stats + "\n")

        allxy = np.vstack([real["p"], real["c"], sim["p"]])
        allxy = allxy[np.isfinite(allxy).all(1)]
        lo, hi = allxy.min(0) - 0.01, allxy.max(0) + 0.01
        span, mid = max(hi - lo), (lo + hi) / 2
        lo, hi = mid - span / 2, mid + span / 2

        def frame_axes(ax, t):
            ax.set_xlim(hi[1] * 100, lo[1] * 100); ax.set_ylim(lo[0] * 100, hi[0] * 100)
            ax.set_aspect("equal"); ax.grid(alpha=.3); ax.set_title(t, fontsize=12)
            ax.set_xlabel("y [cm] (robot base frame)"); ax.set_ylabel("x [cm]")

        # static figure
        fig = plt.figure(figsize=(11, 9.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.3])
        for i, (R, lab) in enumerate(((sim, "Simulation (identified model)"), (real, "Real robot"))):
            ax = fig.add_subplot(gs[0, i])
            ax.plot(R["c"][:, 1] * 100, R["c"][:, 0] * 100, color=C_CUBE, lw=1.5, label="cube (recorded path)")
            ax.plot(R["p"][:, 1] * 100, R["p"][:, 0] * 100, color=C_GRIP, lw=1.2, label="gripper")
            e = e_s if R is sim else e_r
            frame_axes(ax, f"{lab}\nRMS error {rms(e, R['t']):.1f} mm")
            ax.legend(fontsize=8, loc="upper right")
        ax = fig.add_subplot(gs[1, :])
        ax.plot(sim["t"], e_s, color="#6a1b9a", lw=1.2, label="simulation")
        ax.plot(real["t"], e_r, color="#2e7d32", lw=1.2, label="real robot")
        ax.set_xlabel("t [s]"); ax.set_ylabel("|gripper - cube| [mm]"); ax.grid(alpha=.3); ax.legend(fontsize=9)
        fig.suptitle(f"{title} ({gain}): simulation vs real robot, same cube path", fontsize=13)
        fig.tight_layout()
        png = os.path.join(outdir, name + ".png")
        fig.savefig(png, dpi=120)
        plt.close(fig)
        print("  saved", png)
        if a.no_video:
            continue

        # video: sim | real | camera
        cam = cv2.VideoCapture(os.path.join(d, "zed_clean.mp4"))
        fig, axs = plt.subplots(1, 2, figsize=(10, 5.4), dpi=80)
        arts = []
        for ax, R, lab in ((axs[0], sim, "Simulation"), (axs[1], real, "Real robot")):
            frame_axes(ax, lab)
            tcl, = ax.plot([], [], color=C_CUBE, lw=1.5, alpha=.6)
            tpl, = ax.plot([], [], color=C_GRIP, lw=1.2, alpha=.6)
            mc, = ax.plot([], [], "s", color=C_CUBE, ms=12, label="cube")
            mp, = ax.plot([], [], "x", color=C_GRIP, ms=14, mew=3, label="gripper")
            tx = ax.text(0.03, 0.03, "", transform=ax.transAxes, fontsize=11,
                         bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
            ax.legend(fontsize=8, loc="upper right")
            arts.append((R, tcl, tpl, mc, mp, tx, e_s if R is sim else e_r))
        fig.suptitle(f"{title} ({gain}), real time", fontsize=12)
        fig.tight_layout()
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        cam_w = int(round(h * 16 / 9))
        tmp = os.path.join(outdir, name + "_mp4v.mp4")
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w + cam_w, h))
        last_cam = np.zeros((h, cam_w, 3), np.uint8)
        for tt in np.arange(0.0, real["t"][-1], 1.0 / FPS):
            for R, tcl, tpl, mc, mp, tx, e in arts:
                m = (R["t"] <= tt) & (R["t"] >= tt - TRAIL_S)
                k = min(np.searchsorted(R["t"], tt), len(R["t"]) - 1)
                tcl.set_data(R["c"][m, 1] * 100, R["c"][m, 0] * 100)
                tpl.set_data(R["p"][m, 1] * 100, R["p"][m, 0] * 100)
                mc.set_data([R["c"][k, 1] * 100], [R["c"][k, 0] * 100])
                mp.set_data([R["p"][k, 1] * 100], [R["p"][k, 0] * 100])
                tx.set_text(f"t {tt:4.1f} s   error {e[k]:5.1f} mm")
            fig.canvas.draw()
            img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)
            cam.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
            ok, cf = cam.read()
            if ok:
                last_cam = cv2.resize(cf, (cam_w, h))
                cv2.putText(last_cam, "ZED camera", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            vw.write(np.hstack([img, last_cam]))
        vw.release()
        plt.close(fig)
        mp4 = os.path.join(outdir, name + ".mp4")
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "23", mp4], check=True)
            os.remove(tmp)
        else:
            os.replace(tmp, mp4)
        print("  saved", mp4)


if __name__ == "__main__":
    main()
