#!/usr/bin/env python3
"""Move to a joint target in STAGES (one joint group at a time), e.g. to recover a folded
arm to Home without sweeping the tool along the table.

Each stage: FK path check (tool z never below stage-start z - Z_DROP_TOL and >= --min-z),
then ReachJointAngles (duration from peak-speed limit) with a UDP watchdog
(joint speed, tool z floor, timeout) -> Base.Stop(). Ctrl+C -> Stop().

    --target home | q1 q2 q3 q4 q5 q6
    --order 1 2 3,4,5 0     joint groups (0-based indices) in execution order
    --check-only / --i-confirm-motion
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from kortex_api.autogen.messages import Base_pb2  # noqa: E402

from move_to_pose import MAX_JOINT_SPEED_CAP, PEAK_TO_MEAN, fk, wrap180  # noqa: E402
from robt615.kortex_io import KortexIO  # noqa: E402

HOME = [0.0, 344.0, 75.0, 0.0, 300.0, 0.0]
N_CHECK = 30
Z_DROP_TOL = 0.01


def stage_path(io, qa, qb):
    pts = []
    for k in range(N_CHECK + 1):
        s = k / N_CHECK
        q = [a + s * wrap180(b - a) for a, b in zip(qa, qb)]
        pts.append(fk(io, q)[0])
    return pts


def execute(io, qb, duration, z_floor, speed, log):
    action = Base_pb2.Action()
    action.name = "robt615_staged_move"
    rja = action.reach_joint_angles
    for i, v in enumerate(qb):
        j = rja.joint_angles.joint_angles.add()
        j.joint_identifier, j.value = i, float(v) % 360.0
    rja.constraint.type = Base_pb2.JOINT_CONSTRAINT_DURATION
    rja.constraint.value = duration
    done, result = threading.Event(), {}

    def cb(n):
        if n.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
            result["event"] = Base_pb2.ActionEvent.Name(n.action_event)
            done.set()

    handle = io.base.OnNotificationActionTopic(cb, Base_pb2.NotificationOptions())
    lim_vel = 1.5 * speed + 3.0
    reason, max_v, t0 = None, 0.0, time.perf_counter()
    try:
        io.base.ExecuteAction(action)
        while not done.is_set():
            fb = io.cyclic.RefreshFeedback()
            z = fb.base.tool_pose_z
            v = max(abs(x.velocity) for x in fb.actuators)
            max_v = max(max_v, v)
            if v > lim_vel:
                reason = f"joint speed {v:.1f} deg/s > {lim_vel:.1f}"
            elif z < z_floor:
                reason = f"tool z {z:.3f} < floor {z_floor:.3f}"
            elif time.perf_counter() - t0 > duration + 10.0:
                reason = "timeout"
            if reason:
                io.base.Stop()
                log(f"WATCHDOG STOP: {reason}")
                break
            time.sleep(0.01)
    except BaseException:
        io.base.Stop()
        log("exception -> Stop() sent")
        raise
    finally:
        io.base.Unsubscribe(handle)
    time.sleep(0.5)
    ok = reason is None and result.get("event") == "ACTION_END"
    log(f"  {result.get('event', 'no event')}, {time.perf_counter() - t0:.1f} s, max joint speed {max_v:.1f} deg/s")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", nargs="+", default=["home"])
    ap.add_argument("--order", nargs="+", default=["1", "2", "3,4,5", "0"])
    ap.add_argument("--max-joint-speed", type=float, default=8.0)
    ap.add_argument("--min-z", type=float, default=0.0, help="absolute tool z floor along the path")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--i-confirm-motion", action="store_true")
    a = ap.parse_args()
    if not a.check_only and not a.i_confirm_motion:
        sys.exit("refused: pass --i-confirm-motion to move (or --check-only)")
    target = HOME if a.target == ["home"] else [float(v) for v in a.target]
    groups = [[int(i) for i in g.split(",")] for g in a.order]
    speed = min(a.max_joint_speed, MAX_JOINT_SPEED_CAP)
    with KortexIO() as io:
        if io.servoing_mode() != "SINGLE_LEVEL_SERVOING":
            sys.exit("refused: servoing mode is not SINGLE_LEVEL_SERVOING")
        print("arm state:", io.clear_faults_if_any())
        q = [wrap180(x.position) for x in io.cyclic.RefreshFeedback().actuators]
        print("start joints", [round(v % 360, 1) for v in q])
        plan = []
        for g in groups:                         # check the whole plan before any motion
            qb = list(q)
            for i in g:
                qb[i] = wrap180(target[i])
            pts = stage_path(io, q, qb)
            z0, zmin = pts[0][2], min(p[2] for p in pts)
            dq = max(abs(wrap180(b - c)) for b, c in zip(qb, q))
            print(f"stage joints {[i + 1 for i in g]}: max|dq| {dq:.1f} deg, z {z0:.3f} -> {pts[-1][2]:.3f} "
                  f"(min {zmin:.3f}), end xyz {tuple(round(c, 3) for c in pts[-1])}")
            if zmin < z0 - Z_DROP_TOL or zmin < a.min_z:
                sys.exit("refused: tool would go down in this stage")
            plan.append((qb, dq, min(z0, zmin) - 0.02))
            q = qb
        if a.check_only:
            print("check OK (no motion)")
            return
        for k, (qb, dq, z_floor) in enumerate(plan):
            if dq < 0.05:
                continue
            duration = max(3.0, PEAK_TO_MEAN * dq / speed)
            print(f"stage {k + 1}/{len(plan)}: {duration:.1f} s")
            if not execute(io, qb, duration, z_floor, speed, print):
                sys.exit("stopped")
        fb = io.cyclic.RefreshFeedback()
        print("final joints", [round(x.position, 1) for x in fb.actuators],
              "tool", tuple(round(c, 3) for c in (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z)))


if __name__ == "__main__":
    main()
