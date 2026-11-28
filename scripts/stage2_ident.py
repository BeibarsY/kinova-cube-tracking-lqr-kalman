#!/usr/bin/env python3
"""Stage 2a: step responses of the Cartesian velocity loop (twist commands, BASE frame).

Per axis (x, then y), per amplitude (1 and 2 cm/s), REPS times:
    +amp for T_ON  ->  0 for T_OFF  ->  -amp for T_ON  ->  0 for T_OFF
(net displacement ~0). Commands at 40 Hz (Base RPC is the bottleneck), state logged at 250 Hz
by a separate UDP session (FeedbackLogger).

Safety: start pose reached with move_checked; every command passes the workspace box filter
(lookahead) and |v| <= box.max_speed; watchdog: joint speed, tool speed, feedback age;
Stop() at the end / on any exception / Ctrl+C.

Output: data/ident/steps_<ts>_cmd.csv (t_call, t_ret, vx, vy) and _fb.csv (250 Hz state).
Then fit with scripts/stage2_fit.py.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from move_to_pose import MoveRefused, move_checked  # noqa: E402
from robt615.kortex_io import FeedbackLogger, KortexIO  # noqa: E402
from robt615.safety import WorkspaceBox  # noqa: E402

START = (0.34, -0.02, 0.22)
THETA = (180.0, 0.0, 0.0)
T_ON, T_OFF = 1.5, 1.5
AMPS = (0.01, 0.02)
REPS = 3
DT = 0.025
LOOKAHEAD = 0.15
MAX_JOINT_VEL = 20.0
MAX_TOOL_SPEED = 0.05
MAX_FB_AGE = 0.1


def schedule():
    """List of (t_start, vx, vy) segments; returns (segments, total duration)."""
    seg, t = [], 1.0          # 1 s of zeros first
    seg.append((0.0, 0.0, 0.0))
    for axis in ("x", "y"):
        for amp in AMPS:
            for _ in range(REPS):
                for v, dur in ((amp, T_ON), (0.0, T_OFF), (-amp, T_ON), (0.0, T_OFF)):
                    seg.append((t, v if axis == "x" else 0.0, v if axis == "y" else 0.0))
                    t += dur
        seg.append((t, 0.0, 0.0))
        t += 1.0
    return seg, t


CHIRP_T, CHIRP_F0, CHIRP_F1, CHIRP_A = 20.0, 0.2, 2.0, 0.02


def chirp_schedule():
    """x chirp, 2 s rest, y chirp. Returns (fn(t) -> (vx, vy), total)."""
    def v(tt):
        if tt < 0 or tt > CHIRP_T:
            return 0.0
        ph = 2 * math.pi * (CHIRP_F0 * tt + (CHIRP_F1 - CHIRP_F0) * tt * tt / (2 * CHIRP_T))
        return CHIRP_A * math.sin(ph)

    def fn(t):
        tx, ty = t - 1.0, t - (1.0 + CHIRP_T + 2.0)
        return v(tx), v(ty)
    return fn, 1.0 + CHIRP_T + 2.0 + CHIRP_T + 1.0


def cmd_at(seg, t):
    cur = seg[0]
    for s in seg:
        if s[0] <= t:
            cur = s
        else:
            break
    return cur[1], cur[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-confirm-motion", action="store_true")
    ap.add_argument("--mode", choices=["steps", "chirp"], default="steps")
    a = ap.parse_args()
    if not a.i_confirm_motion:
        sys.exit("refused: --i-confirm-motion")
    box = WorkspaceBox.from_yaml(os.path.join(ROOT, "config", "workspace.yaml"))
    if a.mode == "chirp":
        fn, total = chirp_schedule()
        seg = None
    else:
        seg, total = schedule()
        fn = None
    out_dir = os.path.join(ROOT, "data", "ident")
    os.makedirs(out_dir, exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    print(f"mode {a.mode}: {total:.1f} s")

    with KortexIO() as io:
        print("arm state:", io.clear_faults_if_any())
        try:
            r = move_checked(io, box, START, THETA, 8.0, True, print)
        except MoveRefused as e:
            sys.exit(f"refused: {e}")
        if not r["ok"]:
            sys.exit("could not reach start pose")
        time.sleep(0.5)
        lg = FeedbackLogger().start()
        cmd_rows, reason = [], None
        t0 = time.perf_counter()
        try:
            while True:
                tick = time.perf_counter()
                t = tick - t0
                if t > total:
                    break
                row = lg.latest()
                p, v_meas, qd = row[1:4], row[4:7], row[7]
                if tick - row[0] > MAX_FB_AGE:
                    reason = f"feedback stale {tick - row[0]:.3f} s"
                elif qd > MAX_JOINT_VEL:
                    reason = f"joint speed {qd:.1f} deg/s"
                elif lg.pose_speed(0.1) > MAX_TOOL_SPEED:
                    reason = f"tool speed {lg.pose_speed(0.1):.3f} m/s (from pose)"
                if reason:
                    break
                vx, vy = fn(t) if fn else cmd_at(seg, t)
                (vx, vy, vz), blocked = box.filter_velocity(p, (vx, vy, 0.0), LOOKAHEAD)
                if blocked:
                    print(f"t={t:.2f} box blocked {blocked}")
                t_call = time.perf_counter()
                io.send_twist(vx, vy, 0.0)
                cmd_rows.append((t_call, time.perf_counter(), vx, vy))
                rest = DT - (time.perf_counter() - tick)
                if rest > 0:
                    time.sleep(rest)
        except BaseException:
            io.stop()
            print("exception -> Stop() sent")
            raise
        finally:
            io.stop()
            time.sleep(0.5)
            lg.stop()
        if reason:
            print("WATCHDOG STOP:", reason)
        cpath = os.path.join(out_dir, f"{a.mode}_{tag}_cmd.csv")
        with open(cpath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_call", "t_ret", "vx", "vy"])
            w.writerows(cmd_rows)
        fpath = os.path.join(out_dir, f"{a.mode}_{tag}_fb.csv")
        lg.save_csv(fpath)
        end = lg.latest()
        print(f"done: {len(cmd_rows)} commands ({len(cmd_rows)/(cmd_rows[-1][0]-cmd_rows[0][0]):.1f} Hz), "
              f"{len(lg.rows)} feedback rows; end pose ({end[1]:.4f}, {end[2]:.4f}, {end[3]:.4f})")
        print("saved", cpath, fpath)


if __name__ == "__main__":
    main()
