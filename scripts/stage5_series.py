#!/usr/bin/env python3
"""Stage 5 series with the programmed cube on the real robot (or --dry: virtual robot).

Plan: for rep in 1..N: for kind in (circle3, circle6, step8): the 3 controllers in random order,
all with seed = rep (paired: same synthetic camera noise for the three controllers of a rep).
Each run = scripts/track.py --vcube ... --autostart (moves to START with a checked motion, then
tracks for the duration). State in data/stage5/<series>/plan.yaml -> resumable.

The series STOPS (and keeps the state) if a run: faulted, was stopped by the operator (Space /
Q / closed window), ended early, or another client is connected to the robot.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
KINDS = {"circle3": (25.0, 0.05), "circle6": (20.0, 0.08), "step8": (20.0, 0.05)}
CTRLS = ["p_raw", "lqr_raw", "lqr_kf"]


def other_client():
    out = subprocess.run(["ss", "-tnup"], capture_output=True, text=True).stdout
    return any("192.168.1.10:" in l and ":67 " not in l for l in out.splitlines())


def make_plan(reps, seed):
    rnd = random.Random(seed)
    plan = []
    for rep in range(1, reps + 1):
        for kind in KINDS:
            order = CTRLS[:]
            rnd.shuffle(order)
            for c in order:
                plan.append({"rep": rep, "kind": kind, "controller": c, "status": "todo", "run_dir": None})
    return plan


def check_run(label, duration):
    runs = sorted(glob.glob(os.path.join(ROOT, "data", "runs", f"*_{label}*")))
    if not runs:
        return None, "no run directory"
    d = runs[-1]
    meta = yaml.safe_load(open(os.path.join(d, "meta.yaml")))
    rows = list(csv.DictReader(open(os.path.join(d, "control.csv"))))
    states = {r["state"] for r in rows}
    run_t = max((float(r["t_run"]) for r in rows if r["state"] in ("RUN", "LOST")), default=0.0)
    if meta.get("fault"):
        return d, f"fault: {meta['fault']}"
    if "STOPPED" in states:
        return d, "stopped by operator"
    if run_t < duration - 1.0:
        return d, f"ended early ({run_t:.1f} s of {duration:.0f})"
    return d, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="s5")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--emax", type=float, default=8.0)
    ap.add_argument("--kp", type=float, default=6.0)
    ap.add_argument("--dry", action="store_true", help="virtual robot (no connection)")
    ap.add_argument("--max-runs", type=int, default=0, help="stop after this many runs (0 = all)")
    ap.add_argument("--i-confirm-motion", action="store_true")
    a = ap.parse_args()
    if not a.dry and not a.i_confirm_motion:
        sys.exit("refused: real robot series needs --i-confirm-motion (or --dry)")
    sdir = os.path.join(ROOT, "data", "stage5", a.series + ("_dry" if a.dry else ""))
    os.makedirs(sdir, exist_ok=True)
    pfile = os.path.join(sdir, "plan.yaml")
    if os.path.exists(pfile):
        st = yaml.safe_load(open(pfile))
        print(f"resuming {pfile}: {sum(p['status'] == 'done' for p in st['plan'])}/{len(st['plan'])} done")
    else:
        st = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "emax": a.emax, "kp": a.kp, "reps": a.reps,
              "dry": a.dry, "plan": make_plan(a.reps, 615)}
        yaml.safe_dump(st, open(pfile, "w"), sort_keys=False)
    plan = st["plan"]
    n_total, done_now = len(plan), 0
    for i, item in enumerate(plan):
        if item["status"] == "done":
            continue
        if a.max_runs and done_now >= a.max_runs:
            print(f"--max-runs {a.max_runs} reached")
            break
        if not a.dry and other_client():
            print("STOP SERIES: another client is connected to the robot")
            break
        dur, vmax = KINDS[item["kind"]]
        label = f"{a.series}{'d' if a.dry else ''}_{item['kind']}_{item['controller']}_r{item['rep']}_{int(time.time())}"
        cmd = [PY, "-u", os.path.join(ROOT, "scripts", "track.py"), "--vcube", item["kind"], "--controller",
               item["controller"], "--emax", str(st["emax"]), "--kp", str(st["kp"]), "--vmax", str(vmax),
               "--duration", str(dur), "--seed", str(item["rep"]), "--autostart", "--label", label]
        cmd += ["--virtual"] if a.dry else ["--i-confirm-motion"]
        print(f"[{i + 1}/{n_total}] rep {item['rep']} {item['kind']:8s} {item['controller']:8s} ...", flush=True)
        env = dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":0"), QT_QPA_PLATFORM="xcb")
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        d, problem = check_run(label, dur)
        tail = (res.stdout + res.stderr).strip().splitlines()[-1:] or [""]
        if res.returncode != 0 or problem:
            item["status"] = "failed"
            item["run_dir"] = d and os.path.relpath(d, ROOT)
            item["problem"] = problem or f"exit code {res.returncode}: {tail[0][:200]}"
            yaml.safe_dump(st, open(pfile, "w"), sort_keys=False)
            print(f"STOP SERIES at run {i + 1}: {item['problem']}")
            print("\n".join((res.stdout + res.stderr).strip().splitlines()[-6:]))
            sys.exit(1)
        item["status"] = "done"
        item["run_dir"] = os.path.relpath(d, ROOT)
        yaml.safe_dump(st, open(pfile, "w"), sort_keys=False)
        done_now += 1
        print(f"      ok -> {item['run_dir']}", flush=True)
        time.sleep(2.0)
    print(f"series {a.series}: {sum(p['status'] == 'done' for p in plan)}/{n_total} done")


if __name__ == "__main__":
    main()
