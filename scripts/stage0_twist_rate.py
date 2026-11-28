#!/usr/bin/env python3
"""Stage 0: how fast can we send twist commands? Sends ONLY ZERO twists.

The robot enters twist (velocity) mode but every component is 0, so it must not move.
Watchdog: a UDP BaseCyclic session reads the state; if the tool moves > MAX_DRIFT_M from the
start pose or any joint exceeds MAX_JOINT_VEL_DEG_S, Stop() is sent and the script aborts.
Base.Stop() is always sent at the end (finally).

Phases:
  A) N_SEND zero twists back-to-back (TCP), watchdog every WATCH_EVERY sends -> pure send rate
  B) N_LOOP iterations of [UDP RefreshFeedback + zero twist] -> rate of a real control loop

Requires --i-confirm-zero-twist (operator confirmation).
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
import time

from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.UDPTransport import UDPTransport
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.messages import Base_pb2, Session_pb2

MAX_DRIFT_M = 0.003
MAX_JOINT_VEL_DEG_S = 1.0
WATCH_EVERY = 10


def open_session(ip, port, transport):
    router = RouterClient(transport, lambda ex: print("Kortex error:", ex))
    transport.connect(ip, port)
    info = Session_pb2.CreateSessionInfo()
    info.username, info.password = "admin", "admin"
    info.session_inactivity_timeout = 60000
    info.connection_inactivity_timeout = 2000
    sm = SessionManager(router)
    sm.CreateSession(info)
    return router, sm


def zero_twist() -> Base_pb2.TwistCommand:
    cmd = Base_pb2.TwistCommand()
    cmd.reference_frame = Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE
    cmd.duration = 0
    t = cmd.twist
    t.linear_x = t.linear_y = t.linear_z = 0.0
    t.angular_x = t.angular_y = t.angular_z = 0.0
    return cmd


class Abort(Exception):
    pass


def check(fb, p0):
    p = (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z)
    drift = math.dist(p, p0)
    vmax = max(abs(a.velocity) for a in fb.actuators)
    if drift > MAX_DRIFT_M or vmax > MAX_JOINT_VEL_DEG_S:
        raise Abort(f"watchdog: drift {drift*1e3:.2f} mm, max joint vel {vmax:.2f} deg/s")
    return drift, vmax


def stats(dts):
    ms = sorted(d * 1e3 for d in dts)
    n = len(ms)
    return (f"mean {statistics.mean(ms):.2f}, median {statistics.median(ms):.2f}, "
            f"p95 {ms[int(0.95*n)-1]:.2f}, max {ms[-1]:.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.1.10")
    ap.add_argument("--n-send", type=int, default=500)
    ap.add_argument("--n-loop", type=int, default=500)
    # Base service is NOT available on UDP:10001 (UNSUPPORTED_SERVICE, verified 2026-11-25)
    ap.add_argument("--base-transport", choices=["tcp"], default="tcp",
                    help="transport for Base (twist) RPCs; feedback always uses UDP")
    ap.add_argument("--i-confirm-zero-twist", action="store_true")
    a = ap.parse_args()
    if not a.i_confirm_zero_twist:
        sys.exit("refused: pass --i-confirm-zero-twist (operator confirmation)")

    if a.base_transport == "tcp":
        tcp = TCPTransport()
        r_tcp, s_tcp = open_session(a.ip, 10000, tcp)
    else:
        tcp = UDPTransport()
        r_tcp, s_tcp = open_session(a.ip, 10001, tcp)
    udp = UDPTransport()
    r_udp, s_udp = open_session(a.ip, 10001, udp)
    base, cyc = BaseClient(r_tcp), BaseCyclicClient(r_udp)
    max_drift = max_v = 0.0
    try:
        mode = base.GetServoingMode()
        print("servoing mode:", Base_pb2.ServoingMode.Name(mode.servoing_mode))
        fb = cyc.RefreshFeedback()
        p0 = (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z)
        print("start tool pose [m]: x=%.4f y=%.4f z=%.4f" % p0)
        cmd = zero_twist()

        # A) pure send rate
        dts, prev = [], time.perf_counter()
        t0 = prev
        for i in range(a.n_send):
            base.SendTwistCommand(cmd)
            now = time.perf_counter()
            dts.append(now - prev)
            prev = now
            if i % WATCH_EVERY == 0:
                d, v = check(cyc.RefreshFeedback(), p0)
                max_drift, max_v = max(max_drift, d), max(max_v, v)
        tA = time.perf_counter() - t0
        print(f"\n=== A) {a.n_send} SendTwistCommand (zero, {a.base_transport.upper()}) ===")
        print(f"  rate: {a.n_send/tA:.1f} Hz   period: {stats(dts)}")
        print(f"  (includes a UDP watchdog read every {WATCH_EVERY} sends)")

        # B) control-loop rate: read state (UDP) + send twist (TCP)
        dts, dread, dsend = [], [], []
        prev = t0 = time.perf_counter()
        for _ in range(a.n_loop):
            ta = time.perf_counter()
            fb = cyc.RefreshFeedback()
            tb = time.perf_counter()
            d, v = check(fb, p0)
            max_drift, max_v = max(max_drift, d), max(max_v, v)
            base.SendTwistCommand(cmd)
            tc = time.perf_counter()
            dread.append(tb - ta); dsend.append(tc - tb); dts.append(tc - prev)
            prev = tc
        tB = time.perf_counter() - t0
        print(f"\n=== B) {a.n_loop} x [UDP RefreshFeedback + zero twist] ===")
        print(f"  loop rate: {a.n_loop/tB:.1f} Hz   period: {stats(dts)}")
        print(f"  read  part: {stats(dread)}")
        print(f"  twist part: {stats(dsend)}")
    except Abort as e:
        print("\n!!! ABORT:", e)
    finally:
        base.Stop()
        time.sleep(0.3)
        fb = cyc.RefreshFeedback()
        p1 = (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z)
        print(f"\nStop() sent. end tool pose [m]: x={p1[0]:.4f} y={p1[1]:.4f} z={p1[2]:.4f}")
        print(f"max drift during run {max_drift*1e3:.2f} mm, max |joint vel| {max_v:.3f} deg/s")
        for s, t in ((s_tcp, tcp), (s_udp, udp)):
            try:
                s.CloseSession()
            finally:
                t.disconnect()


if __name__ == "__main__":
    main()
