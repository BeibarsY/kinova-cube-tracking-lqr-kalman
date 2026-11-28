#!/usr/bin/env python3
"""Stage 0 (read-only): one BaseCyclic feedback packet + feedback read rate.

Does NOT move the robot: only BaseCyclic.RefreshFeedback() is called
(no Base actions, no twist/joint commands).

Usage (Kortex lives in the kinova-memory venv for now):
    ~/kinova-memory/.venv/bin/python scripts/stage0_read_feedback.py [--ip 192.168.1.10] [--n 500]
        [--transport tcp|udp|both]

TCP port 10000 = normal API; UDP port 10001 = Kortex real-time port meant for BaseCyclic.
"""
from __future__ import annotations

import argparse
import statistics
import time

from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.UDPTransport import UDPTransport
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.messages import Session_pb2


class Connection:
    def __init__(self, ip: str, transport: str, user: str, pw: str):
        self.ip, self.kind, self.user, self.pw = ip, transport, user, pw

    def __enter__(self):
        if self.kind == "udp":
            self.transport, port = UDPTransport(), 10001
        else:
            self.transport, port = TCPTransport(), 10000
        self.router = RouterClient(self.transport, lambda ex: print("Kortex error:", ex))
        self.transport.connect(self.ip, port)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = self.user, self.pw
        info.session_inactivity_timeout = 60000
        info.connection_inactivity_timeout = 2000
        self.session = SessionManager(self.router)
        self.session.CreateSession(info)
        return BaseCyclicClient(self.router)

    def __exit__(self, *exc):
        try:
            self.session.CloseSession()
        finally:
            self.transport.disconnect()


def print_packet(fb) -> None:
    print(f"{'joint':>5} {'position[deg]':>14} {'velocity[deg/s]':>16} {'torque[Nm]':>11} {'current_motor[A]':>17}")
    for i, a in enumerate(fb.actuators):
        print(f"{i + 1:>5} {a.position:>14.3f} {a.velocity:>16.3f} {a.torque:>11.3f} {a.current_motor:>17.3f}")
    b = fb.base
    print(f"tool_pose_x = {b.tool_pose_x:.4f} m")
    print(f"tool_pose_y = {b.tool_pose_y:.4f} m")
    print(f"tool_pose_z = {b.tool_pose_z:.4f} m")
    print(f"(tool_pose_theta_x/y/z = {b.tool_pose_theta_x:.2f}, {b.tool_pose_theta_y:.2f}, "
          f"{b.tool_pose_theta_z:.2f} deg)")


def measure_rate(cyclic, n: int) -> dict:
    for _ in range(10):  # warm-up
        cyclic.RefreshFeedback()
    dts, stamps = [], []
    t_start = time.perf_counter()
    prev = t_start
    for _ in range(n):
        fb = cyclic.RefreshFeedback()
        now = time.perf_counter()
        dts.append(now - prev)
        # frame_id only echoes the command frame (always 0 without commands), so freshness is
        # judged by whether the measured actuator values changed since the previous packet.
        stamps.append(tuple(round(v, 6) for a in fb.actuators
                            for v in (a.position, a.velocity, a.torque, a.current_motor)))
        prev = now
    total = time.perf_counter() - t_start
    dts_ms = sorted(d * 1e3 for d in dts)
    return {
        "n": n, "total_s": total, "hz": n / total,
        "mean_ms": statistics.mean(dts_ms), "median_ms": statistics.median(dts_ms),
        "p95_ms": dts_ms[int(0.95 * n) - 1], "max_ms": dts_ms[-1],
        "fresh": sum(1 for a, b in zip(stamps, stamps[1:]) if a != b),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.1.10")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--transport", choices=["tcp", "udp", "both"], default="both")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin")
    args = ap.parse_args()

    kinds = ["tcp", "udp"] if args.transport == "both" else [args.transport]
    for k, kind in enumerate(kinds):
        with Connection(args.ip, kind, args.user, args.password) as cyclic:
            if k == 0:
                print(f"=== One BaseCyclic feedback packet ({kind.upper()}) ===")
                print_packet(cyclic.RefreshFeedback())
                print()
            r = measure_rate(cyclic, args.n)
            print(f"=== {kind.upper()}: {r['n']} RefreshFeedback() in a row ===")
            print(f"  rate      : {r['hz']:.1f} Hz  (total {r['total_s']:.3f} s)")
            print(f"  period ms : mean {r['mean_ms']:.2f}, median {r['median_ms']:.2f}, "
                  f"p95 {r['p95_ms']:.2f}, max {r['max_ms']:.2f}")
            print(f"  fresh packets (values changed vs previous): {r['fresh']} / {r['n'] - 1}")
            print()


if __name__ == "__main__":
    main()
