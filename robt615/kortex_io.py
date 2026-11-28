"""Kortex sessions: Base (twist, Stop) over TCP:10000, BaseCyclic (state) over UDP:10001.

Stage 0 (2026-11-25): Base RPCs run at 40 Hz on TCP (robot-side 25 ms cycle), Base is NOT
served on UDP; BaseCyclic on UDP reads at ~800 Hz.
"""
from __future__ import annotations

from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.UDPTransport import UDPTransport
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.messages import Base_pb2, Errors_pb2, Session_pb2


def is_not_in_control(exc: Exception) -> bool:
    """True if Kortex refused a command because another client (Web App, handheld
    gamepad, another program) has control of the arm: ERROR_DEVICE / SESSION_NOT_IN_CONTROL."""
    try:
        return exc.get_error_sub_code() == Errors_pb2.SESSION_NOT_IN_CONTROL
    except AttributeError:
        return "SESSION_NOT_IN_CONTROL" in str(exc)


def _session(ip, port, transport, user, pw):
    router = RouterClient(transport, lambda ex: print("Kortex error:", ex))
    transport.connect(ip, port)
    info = Session_pb2.CreateSessionInfo()
    info.username, info.password = user, pw
    info.session_inactivity_timeout = 60000
    info.connection_inactivity_timeout = 2000
    sm = SessionManager(router)
    sm.CreateSession(info)
    return router, sm


class KortexIO:
    def __init__(self, ip="192.168.1.10", user="admin", pw="admin"):
        self.ip, self.user, self.pw = ip, user, pw

    def __enter__(self):
        self._tcp, self._udp = TCPTransport(), UDPTransport()
        r_tcp, self._s_tcp = _session(self.ip, 10000, self._tcp, self.user, self.pw)
        r_udp, self._s_udp = _session(self.ip, 10001, self._udp, self.user, self.pw)
        self.base, self.cyclic = BaseClient(r_tcp), BaseCyclicClient(r_udp)
        return self

    def __exit__(self, *exc):
        for s, t in ((self._s_tcp, self._tcp), (self._s_udp, self._udp)):
            try:
                s.CloseSession()
            except Exception as e:  # noqa: BLE001
                print("CloseSession failed:", e)
            finally:
                t.disconnect()

    def servoing_mode(self) -> str:
        return Base_pb2.ServoingMode.Name(self.base.GetServoingMode().servoing_mode)

    def arm_state(self) -> str:
        return Base_pb2.ArmState.Name(self.base.GetArmState().active_state)

    def clear_faults_if_any(self) -> str:
        """ClearFaults only if the arm is in fault (no motion). Returns the resulting state."""
        import time
        st = self.arm_state()
        if st == "ARMSTATE_IN_FAULT":
            print("arm in fault -> ClearFaults()")
            self.base.ClearFaults()
            time.sleep(1.0)
            st = self.arm_state()
        return st

    def send_twist(self, vx, vy, vz) -> None:
        """Linear twist in the BASE frame [m/s], zero angular, duration 0 (= until next cmd)."""
        cmd = Base_pb2.TwistCommand()
        cmd.reference_frame = Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE
        cmd.duration = 0
        t = cmd.twist
        t.linear_x, t.linear_y, t.linear_z = float(vx), float(vy), float(vz)
        t.angular_x = t.angular_y = t.angular_z = 0.0
        self.base.SendTwistCommand(cmd)

    def stop(self) -> None:
        self.base.Stop()


class CyclicReader:
    """Read-only BaseCyclic session over UDP (no Base session, cannot command the arm).
    Can run next to another client that has control (e.g. keyboard_jog)."""

    def __init__(self, ip="192.168.1.10", user="admin", pw="admin"):
        self.ip, self.user, self.pw = ip, user, pw

    def __enter__(self):
        self._udp = UDPTransport()
        r, self._s = _session(self.ip, 10001, self._udp, self.user, self.pw)
        self.cyclic = BaseCyclicClient(r)
        return self

    def __exit__(self, *exc):
        try:
            self._s.CloseSession()
        finally:
            self._udp.disconnect()

    def tool(self):
        """-> ((x, y, z) m, (theta_x, theta_y, theta_z) deg, max |joint velocity| deg/s)"""
        fb = self.cyclic.RefreshFeedback()
        b = fb.base
        return ((b.tool_pose_x, b.tool_pose_y, b.tool_pose_z),
                (b.tool_pose_theta_x, b.tool_pose_theta_y, b.tool_pose_theta_z),
                max(abs(a.velocity) for a in fb.actuators))


class FeedbackLogger:
    """Background thread with its own read-only UDP session: logs
    (t_perf, x, y, z, vx, vy, vz, max|qdot|) at ~rate_hz. t_perf = time.perf_counter() when the
    packet arrived (UDP RefreshFeedback ~1 ms). latest() is thread-safe."""

    def __init__(self, ip="192.168.1.10", rate_hz=250.0):
        import threading
        self.ip, self.dt = ip, 1.0 / rate_hz
        self.rows: list[tuple] = []
        self._lock = threading.Lock()
        self._run = False
        self._thread = None
        self.error = None

    def start(self):
        import threading
        import time
        self._run = True
        ready = threading.Event()

        def loop():
            try:
                with CyclicReader(self.ip) as r:
                    ready.set()
                    nxt = time.perf_counter()
                    fails = 0
                    while self._run:
                        try:
                            fb = r.cyclic.RefreshFeedback()
                            fails = 0
                        except Exception:   # transient UDP hiccup: retry a few times
                            fails += 1
                            if fails > 5:
                                raise
                            time.sleep(0.01)
                            continue
                        t = time.perf_counter()
                        b = fb.base
                        row = (t, b.tool_pose_x, b.tool_pose_y, b.tool_pose_z,
                               b.tool_twist_linear_x, b.tool_twist_linear_y, b.tool_twist_linear_z,
                               max(abs(a.velocity) for a in fb.actuators),
                               tuple(a.position for a in fb.actuators))
                        with self._lock:
                            self.rows.append(row)
                        nxt += self.dt
                        time.sleep(max(0.0, nxt - time.perf_counter()))
            except Exception as e:  # noqa: BLE001
                self.error = e
                ready.set()

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        ready.wait(5)
        t0 = time.time()
        # wait for the first row, but never forever (2026-11-26: a run hung 8 min here when the
        # logger thread died after connecting)
        while not self.rows:
            if self.error:
                raise RuntimeError(f"FeedbackLogger thread failed: {self.error!r}")
            if time.time() - t0 > 3.0:
                raise RuntimeError("FeedbackLogger: no feedback within 3 s")
            time.sleep(0.01)
        return self

    def latest(self):
        with self._lock:
            return self.rows[-1]

    def joint_speed(self, window=0.08):
        """max |dq/dt| [deg/s] from joint positions over `window` s (the actuator velocity
        feedback has single-sample spikes: 18 deg/s while commanding 1.6 cm/s, 2026-11-26)."""
        with self._lock:
            last = self.rows[-1]
            k = len(self.rows) - 1
            while k > 0 and last[0] - self.rows[k][0] < window:
                k -= 1
            first = self.rows[k]
        dt = last[0] - first[0]
        if dt <= 0:
            return 0.0
        return max(abs((a - b + 180.0) % 360.0 - 180.0) for a, b in zip(last[8], first[8])) / dt

    def pose_speed(self, window=0.1):
        """|v| from tool positions over the last `window` s. The robot's tool_twist feedback is
        too noisy for a watchdog (spikes to 2.5x the real speed while moving, 2026-11-26)."""
        with self._lock:
            last = self.rows[-1]
            k = len(self.rows) - 1
            while k > 0 and last[0] - self.rows[k][0] < window:
                k -= 1
            first = self.rows[k]
        dt = last[0] - first[0]
        if dt <= 0:
            return 0.0
        return sum((a - b) ** 2 for a, b in zip(last[1:4], first[1:4])) ** 0.5 / dt

    def stop(self):
        self._run = False
        if self._thread:
            self._thread.join(timeout=2)

    def save_csv(self, path):
        import csv
        with self._lock:
            rows = list(self.rows)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x", "y", "z", "vx", "vy", "vz", "qdot_max"])
            w.writerows(rows)
