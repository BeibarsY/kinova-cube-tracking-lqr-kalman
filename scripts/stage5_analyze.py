#!/usr/bin/env python3
"""Stage 5 metrics for runs with a programmed cube (true cube position logged).

Per run (RUN ticks only):
  rms_mm          RMS |gripper - true cube| (circles: t > T_SKIP; step: whole run)
  lag_ms          shift of the cube trajectory that best explains the gripper (circles)
  rms_after_lag   residual after that shift
  u_rms_cm_s      RMS |commanded xy velocity|           (control effort)
  rough_cm_s2     RMS |du|/Ts                            (command roughness)
  sat_pct         share of ticks with saturated command
  step: settle_s  per jump, time until |error| stays < 5 mm;  overshoot_mm past the target
Usage: stage5_analyze.py <glob-substring> [--plots out_dir]
Output: CSV next to the runs (data/stage5/metrics_<tag>.csv) + console summary (+ box plots).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T_SKIP = 2.0
TS = 0.025


def run_metrics(d):
    meta = yaml.safe_load(open(os.path.join(d, "meta.yaml")))
    rows = [x for x in csv.DictReader(open(os.path.join(d, "control.csv"))) if x["state"] in ("RUN", "LOST")]
    f = lambda k: np.array([float(x[k]) for x in rows])
    t = f("t_run")
    P = np.c_[f("px"), f("py")]
    C = np.c_[f("true_cx"), f("true_cy")]
    U = np.c_[f("vx"), f("vy")]
    e = np.linalg.norm(P - C, axis=1)
    kind = meta.get("vcube")
    out = {"run": os.path.basename(d), "controller": meta["controller"], "vcube": kind, "seed": meta.get("seed"),
           "vmax": meta["vmax"], "fault": meta.get("fault"), "lost_ticks": sum(1 for x in rows if x["state"] == "LOST"),
           "duration_s": float(t[-1]) if len(t) else 0.0}
    m = t > (T_SKIP if kind != "step8" else 0.0)
    out["rms_mm"] = float(np.sqrt(np.mean(e[m] ** 2)) * 1000)
    out["max_mm"] = float(e[m].max() * 1000)
    out["u_rms_cm_s"] = float(np.sqrt(np.mean(np.sum(U[m] ** 2, axis=1))) * 100)
    du = np.linalg.norm(np.diff(U, axis=0), axis=1) / TS
    out["rough_cm_s2"] = float(np.sqrt(np.mean(du[m[1:]] ** 2)) * 100)
    out["sat_pct"] = float(np.mean(f("sat")[m]) * 100)
    if kind != "step8":
        best = (np.inf, 0)
        for k in range(0, 40):
            pe, ce = P[m][k:], C[m][: m.sum() - k]
            s = np.sqrt(np.mean(np.sum((pe - ce) ** 2, axis=1)))
            if s < best[0]:
                best = (s, k * TS * 1000)
        out["lag_ms"], out["rms_after_lag_mm"] = float(best[1]), float(best[0] * 1000)
    else:
        # programmed schedule: a jump starts every 4 s from t = 2 s (0.3 s min-jerk move);
        # settle = time from the jump START until |error| stays < 5 mm
        t_jumps = [tj for tj in np.arange(2.0, t[-1], 4.0) if tj + 3.9 <= t[-1] + 0.05]
        settles, overs = [], []
        for tj in t_jumps:
            k = int(np.searchsorted(t, tj))
            end = int(np.searchsorted(t, tj + 3.95))
            seg_e = e[k:end]
            if end - k < 20:
                continue
            bad = np.where(seg_e > 0.005)[0]
            settles.append((t[k + bad[-1]] - t[k]) if len(bad) else 0.0)
            if bad.size and bad[-1] >= len(seg_e) - 2:
                settles[-1] = np.nan                      # did not settle within the 4 s segment
            start, target = C[max(k - 1, 0)], C[min(int(np.searchsorted(t, tj + 0.35)), len(C) - 1)]
            dvec = (target - start) / np.linalg.norm(target - start)
            proj = (P[k:end] - target) @ dvec
            overs.append(max(0.0, float(proj.max())) * 1000)
        out["n_steps"] = len(settles)
        out["settle_s"] = float(np.nanmean(settles)) if settles else np.nan
        out["overshoot_mm"] = float(np.mean(overs)) if overs else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--plots", default=None)
    a = ap.parse_args()
    runs = sorted(d for d in glob.glob(os.path.join(ROOT, "data", "runs", f"*{a.pattern}*"))
                  if os.path.exists(os.path.join(d, "meta.yaml")))
    res = [run_metrics(d) for d in runs]
    res = [r for r in res if r["vcube"]]
    if not res:
        sys.exit("no programmed-cube runs found")
    os.makedirs(os.path.join(ROOT, "data", "stage5"), exist_ok=True)
    keys = sorted({k for r in res for k in r}, key=lambda k: list(res[0].keys()).index(k) if k in res[0] else 99)
    out = os.path.join(ROOT, "data", "stage5", f"metrics_{a.pattern.strip('_')}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, restval="")
        w.writeheader(); w.writerows(res)
    print(f"{len(res)} runs -> {out}")
    for kind in ("circle3", "circle6", "step8"):
        sub = [r for r in res if r["vcube"] == kind]
        if not sub:
            continue
        print(f"\n== {kind} ==")
        cols = (["rms_mm", "lag_ms", "rms_after_lag_mm"] if kind != "step8" else ["rms_mm", "settle_s", "overshoot_mm"]) + \
               ["u_rms_cm_s", "rough_cm_s2", "sat_pct"]
        print(f"{'controller':10s} {'n':>2s} " + " ".join(f"{c:>17s}" for c in cols))
        for ctrl in ("p_raw", "lqr_raw", "lqr_kf"):
            rr = [r for r in sub if r["controller"] == ctrl]
            if not rr:
                continue
            cells = []
            for c in cols:
                v = np.array([r.get(c, np.nan) for r in rr], float)
                cells.append(f"{np.nanmean(v):8.2f} ±{np.nanstd(v):6.2f}" if len(v) > 1 else f"{v[0]:8.2f}        ")
            faults = sum(1 for r in rr if r["fault"])
            lost = sum(r["lost_ticks"] for r in rr)
            print(f"{ctrl:10s} {len(rr):2d} " + " ".join(f"{c:>17s}" for c in cells) + (f"  FAULTS {faults}" if faults else "")
                  + (f"  LOST TICKS {lost} (check!)" if lost else ""))
    if a.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(a.plots, exist_ok=True)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
        for i, kind in enumerate(("circle3", "circle6", "step8")):
            data = [[r["rms_mm"] for r in res if r["vcube"] == kind and r["controller"] == c]
                    for c in ("p_raw", "lqr_raw", "lqr_kf")]
            ax[i].boxplot(data, labels=["P raw", "LQR raw", "LQR+KF"])
            ax[i].set_title(kind); ax[i].set_ylabel("RMS error [mm]"); ax[i].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(a.plots, "rms_box.png"), dpi=110)
        print("plots ->", a.plots)


if __name__ == "__main__":
    main()
