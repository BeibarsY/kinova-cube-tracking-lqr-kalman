#!/usr/bin/env python3
"""Move the tool to a Cartesian pose with a CHECKED joint-space motion.

1. IK (robot-side ComputeInverseKinematics, guess = current joints) for the target pose;
   if --theta is omitted, tries "pointing down" (180, 0, tz) for several tz and keeps the
   solution with the smallest max joint change.
2. Path check before motion: N_CHECK points of the joint-space interpolation are run through
   robot-side FK; every point must be inside the workspace box (+PATH_MARGIN) and outside the
   factory Base Protection Zone (cylinder x0=-0.05, r=0.35, h=0.17) with ZONE_MARGIN.
3. Motion: ReachJointAngles, duration = max|dq| / max_joint_speed (>= 3 s).
   Watchdog over UDP at ~100 Hz: joint speed, tool z, tool leaves the checked region,
   timeout -> Base.Stop().  Stop() also on Ctrl+C / any exception.

    --check-only            steps 1-2, no motion
    --i-confirm-motion      required to move
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kortex_api.autogen.messages import Base_pb2  # noqa: E402

from robt615.kortex_io import KortexIO  # noqa: E402
from robt615.safety import WorkspaceBox  # noqa: E402

N_CHECK = 60
PATH_MARGIN = 0.02        # path may exceed the box by at most 2 cm (start/target must be inside)
ZONE = (-0.05, 0.0, 0.35, 0.17)   # cylinder x0, y0, radius, height (base frame)
ZONE_MARGIN = 0.03
MIN_TOOL_Z = 0.15
MAX_JOINT_SPEED_CAP = 10.0        # deg/s, hard ceiling (peak)
PEAK_TO_MEAN = 3.0


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def joint_angles_msg(q):
    ja = Base_pb2.JointAngles()
    for i, v in enumerate(q):
        a = ja.joint_angles.add()
        a.joint_identifier, a.value = i, float(v) % 360.0
    return ja


def fk(io, q, retries=5):
    # robot-side FK fails sporadically (METHOD_FAILED) for poses it computes fine on retry
    for k in range(retries):
        try:
            p = io.base.ComputeForwardKinematics(joint_angles_msg(q))
            return (p.x, p.y, p.z), (p.theta_x, p.theta_y, p.theta_z)
        except Exception:  # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(0.05)


def ik(io, xyz, theta, guess):
    d = Base_pb2.IKData()
    c = d.cartesian_pose
    c.x, c.y, c.z = xyz
    c.theta_x, c.theta_y, c.theta_z = theta
    for i, v in enumerate(guess):
        j = d.guess.joint_angles.add()
        j.joint_identifier, j.value = i, float(v) % 360.0
    last = None
    for _ in range(5):   # robot-side IK also fails sporadically (METHOD_FAILED)
        try:
            sol = io.base.ComputeInverseKinematics(d)
            return [a.value for a in sol.joint_angles]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.05)
    raise last


def in_zone(p, margin):
    x0, y0, r, h = ZONE
    return math.hypot(p[0] - x0, p[1] - y0) < r + margin and p[2] < h + margin


def check_path(io, q0, q1, box):
    lo = [l - PATH_MARGIN for l in box.lo]
    hi = [h + PATH_MARGIN for h in box.hi]
    pts, problems = [], []
    for k in range(N_CHECK + 1):
        s = k / N_CHECK
        q = [a + s * wrap180(b - a) for a, b in zip(q0, q1)]
        p, _ = fk(io, q)
        pts.append(p)
        if not all(l <= c <= h for c, l, h in zip(p, lo, hi)):
            problems.append(f"s={s:.2f} outside box+margin: {tuple(round(c, 3) for c in p)}")
        if in_zone(p, ZONE_MARGIN):
            problems.append(f"s={s:.2f} inside base protection zone: {tuple(round(c, 3) for c in p)}")
        if p[2] < MIN_TOOL_Z:
            problems.append(f"s={s:.2f} tool z {p[2]:.3f} < {MIN_TOOL_Z}")
    return pts, problems


class MoveRefused(Exception):
    pass


def move_checked(io, box, xyz, theta=None, speed=8.0, execute=True, log=print, stop_event=None):
    """IK -> FK path check -> (optionally) ReachJointAngles with watchdog.
    Raises MoveRefused if the target/path is not acceptable. Returns a result dict.
    stop_event (threading.Event): if set during motion -> Base.Stop()."""
    speed = min(speed, MAX_JOINT_SPEED_CAP)
    if not box.contains(xyz):
        raise MoveRefused(f"target {tuple(xyz)} outside workspace box")
    fb = io.cyclic.RefreshFeedback()
    q0 = [wrap180(x.position) for x in fb.actuators]
    log(f"start tool {tuple(round(c, 4) for c in (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z))}")
    thetas = [tuple(theta)] if theta else [(180.0, 0.0, tz) for tz in (0, 90, -90, 180, 45, -45, 135, -135)]
    best = None
    for th in thetas:
        try:
            q = [wrap180(x) for x in ik(io, xyz, th, q0)]
        except Exception as e:  # noqa: BLE001
            log(f"IK theta={th}: no solution ({str(e).splitlines()[0][:80]})")
            continue
        dq = max(abs(wrap180(b - c)) for b, c in zip(q, q0))
        if best is None or dq < best[2]:
            best = (th, q, dq)
    if best is None:
        raise MoveRefused("no IK solution")
    th, q1, dq = best
    pts, problems = check_path(io, q0, q1, box)
    log(f"theta={th} max|dq|={dq:.1f} deg; path z [{min(p[2] for p in pts):.3f}, {max(p[2] for p in pts):.3f}] "
        f"x [{min(p[0] for p in pts):.3f}, {max(p[0] for p in pts):.3f}] "
        f"y [{min(p[1] for p in pts):.3f}, {max(p[1] for p in pts):.3f}]")
    if problems:
        raise MoveRefused("path check failed: " + "; ".join(problems[:3]))
    # JOINT_CONSTRAINT_DURATION profile: measured peak/mean joint speed ~2.7 (2026-11-26:
    # 34.8 deg in 5.1 s peaked at 18.6 deg/s) -> size the duration so the PEAK stays <= speed
    duration = max(3.0, PEAK_TO_MEAN * dq / speed)
    log(f"path check OK; duration {duration:.1f} s, peak joint speed <= ~{speed} deg/s")
    if not execute or dq < 0.05:
        return {"ok": True, "moved": False, "duration": duration}

    action = Base_pb2.Action()
    action.name = "robt615_move_to_pose"
    rja = action.reach_joint_angles
    for i, v in enumerate(q1):
        j = rja.joint_angles.joint_angles.add()
        j.joint_identifier, j.value = i, float(v) % 360.0
    rja.constraint.type = Base_pb2.JOINT_CONSTRAINT_DURATION
    rja.constraint.value = duration

    done, result = threading.Event(), {}

    def cb(n):
        if n.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
            result["event"] = Base_pb2.ActionEvent.Name(n.action_event)
            if n.action_event == Base_pb2.ACTION_ABORT:
                result["details"] = Base_pb2.SubErrorCodes.Name(n.abort_details) \
                    if hasattr(Base_pb2, "SubErrorCodes") else n.abort_details
            done.set()

    handle = io.base.OnNotificationActionTopic(cb, Base_pb2.NotificationOptions())
    lim_vel = 1.5 * speed + 3.0   # peak should stay <= speed; stop well above it
    lo = [l - PATH_MARGIN - 0.01 for l in box.lo]
    hi = [h + PATH_MARGIN + 0.01 for h in box.hi]
    reason, max_v, t0 = None, 0.0, time.perf_counter()
    try:
        io.base.ExecuteAction(action)
        while not done.is_set():
            fb = io.cyclic.RefreshFeedback()
            p = (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z)
            v = max(abs(x.velocity) for x in fb.actuators)
            max_v = max(max_v, v)
            if stop_event is not None and stop_event.is_set():
                reason = "operator stop"
            elif v > lim_vel:
                reason = f"joint speed {v:.1f} deg/s > {lim_vel:.1f}"
            elif p[2] < MIN_TOOL_Z - 0.02:
                reason = f"tool z {p[2]:.3f} too low"
            elif not all(l <= c <= h for c, l, h in zip(p, lo, hi)):
                reason = f"tool left checked region: {tuple(round(c, 3) for c in p)}"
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
    fb = io.cyclic.RefreshFeedback()
    p = (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z)
    th_now = (fb.base.tool_pose_theta_x, fb.base.tool_pose_theta_y, fb.base.tool_pose_theta_z)
    err = math.dist(p, xyz)
    log(f"result: {result.get('event', 'no event')} {result.get('details', '')} "
        f"elapsed {time.perf_counter() - t0:.1f} s, max joint speed {max_v:.1f} deg/s; "
        f"final {tuple(round(c, 4) for c in p)} theta={tuple(round(c, 1) for c in th_now)} "
        f"err {err * 1000:.1f} mm")
    ok = reason is None and result.get("event") == "ACTION_END"
    return {"ok": ok, "moved": True, "reason": reason, "event": result.get("event"),
            "final": p, "err_m": err, "max_joint_speed": max_v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xyz", type=float, nargs=3, required=True)
    ap.add_argument("--theta", type=float, nargs=3, default=None)
    ap.add_argument("--max-joint-speed", type=float, default=8.0)
    ap.add_argument("--box", default=os.path.join(ROOT, "config", "workspace.yaml"))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--i-confirm-motion", action="store_true")
    a = ap.parse_args()
    box = WorkspaceBox.from_yaml(a.box)
    if not a.check_only and not a.i_confirm_motion:
        sys.exit("refused: pass --i-confirm-motion to move (or --check-only)")
    with KortexIO() as io:
        if io.servoing_mode() != "SINGLE_LEVEL_SERVOING":
            sys.exit("refused: servoing mode is not SINGLE_LEVEL_SERVOING")
        print("arm state:", io.clear_faults_if_any())
        try:
            r = move_checked(io, box, a.xyz, a.theta, a.max_joint_speed, execute=not a.check_only)
        except MoveRefused as e:
            sys.exit(f"refused: {e}")
        if not r["ok"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
