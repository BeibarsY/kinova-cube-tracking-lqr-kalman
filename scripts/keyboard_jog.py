#!/usr/bin/env python3
"""Keyboard jog of the Gen3 Lite tool in Cartesian space (BASE frame), via Kortex twist.

Keys (window must have focus; work in any layout - matched by physical keycode too):
    Up / Down      +X / -X   (forward / back from the base)
    Left / Right   +Y / -Y
    W / S          +Z / -Z
    Space          Base.Stop(); motion stays blocked until all keys are released
    R              record current pose under a name you type (motion paused meanwhile)
    Q / Esc        Stop() and quit
    Enter          take control back after "control taken by another client"

Motion happens ONLY while a motion key is held; otherwise a zero twist is sent every tick.

Safety:
  * real robot needs --i-confirm-motion; --dry-run simulates the pose and never connects
  * speed 1-2 cm/s (clamped), |v| capped by config/workspace.yaml max_speed
  * workspace box: a velocity component that would leave the box within LOOKAHEAD_S is
    dropped; components pointing back into the box are allowed (you can enter it from outside)
  * a key counts as held only while autorepeat events keep arriving (STALE_S): if the GUI
    hangs or the key events stop, motion stops
  * focus lost -> all keys released
  * watchdogs (latched until restart): joint speed > MAX_JOINT_VEL_DEG_S, measured tool speed
    > MAX_TOOL_SPEED, feedback read failure, twist send failure
  * Base.Stop() on exit, Ctrl+C, and any exception in the control loop
  * ERROR_DEVICE / SESSION_NOT_IN_CONTROL (Web App, gamepad or another program took the arm):
    no crash and no fault latch - keys are released, one zero twist is attempted, nothing more
    is sent, and the jog waits until the operator presses Enter; then a zero twist re-takes
    control and motion stays blocked until all keys are released
  * at start (robot): ClearFaults() if the arm is in fault
"""
from __future__ import annotations

import argparse
import faulthandler
import math
import os
import signal
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, simpledialog

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from robt615.safety import WorkspaceBox  # noqa: E402

DT = 0.025                 # 40 Hz (stage 0: twist RPC takes ~25 ms anyway)
LOOKAHEAD_S = 0.15         # box margin in time: 0.15 s * 2 cm/s = 3 mm
STALE_S = 0.6              # key autorepeat delay is 500 ms -> no event for 0.6 s = released
RELEASE_DEBOUNCE_MS = 40   # X11 autorepeat sends Release+Press pairs; ignore those releases
MAX_JOINT_VEL_DEG_S = 15.0
MAX_TOOL_SPEED = 0.05      # m/s, 2.5x the command ceiling
SPEED_MIN, SPEED_MAX = 0.01, 0.02
DEBUG_KEYS = False

# action -> (keysyms, X keycodes [layout independent], unit velocity)
ACTIONS = {
    "+x": ({"Up"}, {111}, (1, 0, 0)),
    "-x": ({"Down"}, {116}, (-1, 0, 0)),
    "+y": ({"Left"}, {113}, (0, 1, 0)),
    "-y": ({"Right"}, {114}, (0, -1, 0)),
    "+z": ({"w", "W"}, {25}, (0, 0, 1)),
    "-z": ({"s", "S"}, {39}, (0, 0, -1)),
}
KEY_STOP = ({"space"}, {65})
KEY_REC = ({"r", "R"}, {27})
KEY_QUIT = ({"q", "Q", "Escape"}, {24, 9})
KEY_RESUME = ({"Return", "KP_Enter"}, {36, 104})
KEY_CAPTURE = ({"c", "C"}, {54})
# Stage 1: C in this window asks calib_homography.py (if running) to capture a pair.
CAPTURE_REQUEST = os.path.join(ROOT, "data", "calib", "capture_request")
CALIB_STATUS = os.path.join(ROOT, "data", "calib", "status.txt")


def not_in_control(exc: Exception) -> bool:
    try:
        from robt615.kortex_io import is_not_in_control
        return is_not_in_control(exc)
    except ImportError:
        return "SESSION_NOT_IN_CONTROL" in str(exc)


def match(ev, spec) -> bool:
    syms, codes = spec
    return ev.keysym in syms or ev.keycode in codes


class SimRobot:
    """--dry-run stand-in: integrates the commanded velocity, never touches the robot."""

    def __init__(self, start):
        self.p = list(start)
        self.v = [0.0, 0.0, 0.0]
        self.t = time.perf_counter()
        self.other_client_has_control = False   # test hook

    def read(self):
        now = time.perf_counter()
        dt, self.t = now - self.t, now
        self.p = [p + v * dt for p, v in zip(self.p, self.v)]
        return {"p": tuple(self.p), "theta": (0.0, 180.0, 90.0), "joints": [0.0] * 6,
                "joint_vel": [0.0] * 6}

    def _check_control(self):
        if self.other_client_has_control:
            raise RuntimeError("Server error name=ERROR_DEVICE, sub name=SESSION_NOT_IN_CONTROL (sim)")

    def send_twist(self, vx, vy, vz):
        time.sleep(DT)  # mimic the ~25 ms blocking RPC
        self._check_control()
        self.v = [vx, vy, vz]

    def stop(self):
        self._check_control()
        self.v = [0.0, 0.0, 0.0]


class RealRobot:
    def __init__(self, io):
        self.io = io

    def read(self):
        fb = self.io.cyclic.RefreshFeedback()
        b = fb.base
        return {"p": (b.tool_pose_x, b.tool_pose_y, b.tool_pose_z),
                "theta": (b.tool_pose_theta_x, b.tool_pose_theta_y, b.tool_pose_theta_z),
                "joints": [a.position for a in fb.actuators],
                "joint_vel": [a.velocity for a in fb.actuators]}

    def send_twist(self, vx, vy, vz):
        self.io.send_twist(vx, vy, vz)

    def stop(self):
        self.io.stop()


class Jog:
    def __init__(self, robot, box: WorkspaceBox, speed: float, poses_path: str, label: str):
        self.robot, self.box, self.speed = robot, box, speed
        self.poses_path, self.label = poses_path, label
        self.lock = threading.Lock()
        self.last_press: dict[str, float] = {}
        self.last_release: dict[str, float] = {}
        self.stop_request = False
        self.stop_latched = False      # after Space: until all keys released
        self.fault: str | None = None  # watchdog: latched until restart
        self.paused = False            # while typing a pose name
        self.control_lost = False      # another client took control; wait for Enter
        self.resume_request = False
        self.quit = threading.Event()
        self.state = None
        self.cmd = (0.0, 0.0, 0.0)
        self.blocked: list[str] = []
        self.loop_hz = 0.0
        self.last_key = '-'

    # ---------------- keyboard (Tk thread) ----------------
    def on_press(self, ev):
        self.last_key = f"{ev.keysym} ({ev.keycode})"
        if DEBUG_KEYS:
            print(f"{time.perf_counter():.3f} PRESS   keysym={ev.keysym!r} keycode={ev.keycode}", flush=True)
        if match(ev, KEY_QUIT):
            self.quit.set()
            return
        if match(ev, KEY_STOP):
            with self.lock:
                self.stop_request = True
            return
        if match(ev, KEY_RESUME):
            with self.lock:
                self.resume_request = True
            return
        if self.control_lost:
            return
        if match(ev, KEY_CAPTURE):
            os.makedirs(os.path.dirname(CAPTURE_REQUEST), exist_ok=True)
            with open(CAPTURE_REQUEST, "w") as f:
                f.write(str(time.time()))
            return
        if match(ev, KEY_REC):
            self.record()
            return
        for name, (syms, codes, _) in ACTIONS.items():
            if ev.keysym in syms or ev.keycode in codes:
                with self.lock:
                    self.last_press[name] = time.perf_counter()

    def on_release(self, ev, root):
        if DEBUG_KEYS:
            print(f"{time.perf_counter():.3f} RELEASE keysym={ev.keysym!r} keycode={ev.keycode}", flush=True)
        for name, (syms, codes, _) in ACTIONS.items():
            if ev.keysym in syms or ev.keycode in codes:
                t = time.perf_counter()
                with self.lock:
                    self.last_release[name] = t
                root.after(RELEASE_DEBOUNCE_MS, self._finalize_release, name, t)

    def _finalize_release(self, name, t_rel):
        with self.lock:
            if self.last_press.get(name, 0.0) <= t_rel:   # no autorepeat press after it
                self.last_press.pop(name, None)

    def release_all(self, *_):
        with self.lock:
            self.last_press.clear()

    def held(self, now) -> list[str]:
        with self.lock:
            return [n for n, t in self.last_press.items() if now - t < STALE_S]

    # ---------------- control loop (worker thread) ----------------
    def control_loop(self):
        prev_p, prev_t, ticks, t_hz = None, None, 0, time.perf_counter()
        try:
            while not self.quit.is_set():
                t0 = time.perf_counter()
                try:
                    s = self.robot.read()
                except Exception as e:  # noqa: BLE001
                    self._trip(f"feedback read failed: {e}")
                    s = None
                if s is not None:
                    self._watchdogs(s, prev_p, prev_t, t0)
                    prev_p, prev_t = s["p"], t0
                with self.lock:
                    stop_req, self.stop_request = self.stop_request, False
                    resume_req, self.resume_request = self.resume_request, False
                if self.control_lost:
                    # send nothing until the operator presses Enter
                    if resume_req:
                        self._try_retake_control()
                    with self.lock:
                        self.state, self.cmd, self.blocked = s, (0.0, 0.0, 0.0), []
                    rest = DT - (time.perf_counter() - t0)
                    if rest > 0:
                        time.sleep(rest)
                    continue
                if stop_req:
                    try:
                        self.robot.stop()
                    except Exception as e:  # noqa: BLE001
                        if not_in_control(e):
                            self._on_control_lost(e)
                            continue
                        self._trip(f"Stop() failed: {e}")
                    self.stop_latched = True
                held = self.held(t0)
                if self.stop_latched and not held:
                    self.stop_latched = False
                v, blocked = [0.0, 0.0, 0.0], []
                if held and s is not None and not (self.stop_latched or self.fault or self.paused):
                    for n in held:
                        v = [a + self.speed * u for a, u in zip(v, ACTIONS[n][2])]
                    v, blocked = self.box.filter_velocity(s["p"], v, LOOKAHEAD_S)
                if self.fault:
                    v = [0.0, 0.0, 0.0]
                try:
                    self.robot.send_twist(*v)
                except Exception as e:  # noqa: BLE001
                    if not_in_control(e):
                        self._on_control_lost(e)
                        v, blocked = [0.0, 0.0, 0.0], []
                    else:
                        self._trip(f"twist send failed: {e}")
                with self.lock:
                    self.state, self.cmd, self.blocked = s, tuple(v), blocked
                ticks += 1
                if t0 - t_hz >= 1.0:
                    self.loop_hz, ticks, t_hz = ticks / (t0 - t_hz), 0, t0
                rest = DT - (time.perf_counter() - t0)
                if rest > 0:
                    time.sleep(rest)
        finally:
            try:
                self.robot.stop()
                print("Stop() sent")
            except Exception as e:  # noqa: BLE001
                if not_in_control(e):
                    print("Stop() not accepted: another client has control of the arm")
                else:
                    print("Stop() FAILED:", e)

    def _on_control_lost(self, exc):
        if not self.control_lost:
            print("CONTROL LOST: arm taken by another client (Web App / gamepad / other program):",
                  str(exc).splitlines()[0], flush=True)
        self.control_lost = True
        self.release_all()
        try:
            self.robot.send_twist(0.0, 0.0, 0.0)   # one attempt; normally refused as well
        except Exception:  # noqa: BLE001
            pass

    def _try_retake_control(self):
        if self.held(time.perf_counter()):
            print("release all keys, then press Enter", flush=True)
            return
        try:
            self.robot.send_twist(0.0, 0.0, 0.0)
        except Exception as e:  # noqa: BLE001
            if not_in_control(e):
                print("still not in control: close the other client, then press Enter", flush=True)
            else:
                self._trip(f"retake control failed: {e}")
            return
        self.control_lost = False
        self.stop_latched = True       # keys must be released before motion
        print("control regained (zero twist accepted)", flush=True)

    def _watchdogs(self, s, prev_p, prev_t, now):
        jv = max(abs(x) for x in s["joint_vel"])
        if jv > MAX_JOINT_VEL_DEG_S:
            self._trip(f"joint speed {jv:.1f} deg/s > {MAX_JOINT_VEL_DEG_S}")
        if prev_p is not None and now > prev_t:
            sp = math.dist(s["p"], prev_p) / (now - prev_t)
            if sp > MAX_TOOL_SPEED:
                self._trip(f"tool speed {sp*100:.1f} cm/s > {MAX_TOOL_SPEED*100:.0f}")

    def _trip(self, why):
        if self.fault is None:
            self.fault = why
            print("WATCHDOG:", why)
            try:
                self.robot.stop()
            except Exception as e:  # noqa: BLE001
                print("Stop() FAILED:", e)

    # ---------------- pose recording (Tk thread) ----------------
    def record(self):
        self.paused = True
        self.release_all()
        try:
            with self.lock:
                s = self.state
            if s is None:
                messagebox.showerror("record", "no state yet")
                return
            name = simpledialog.askstring("record pose", "Pose name:")
            if not name or not name.strip():
                return
            name = name.strip()
            poses = {}
            if os.path.exists(self.poses_path):
                with open(self.poses_path) as f:
                    poses = yaml.safe_load(f) or {}
            if name in poses and not messagebox.askyesno("record", f"'{name}' exists. Overwrite?"):
                return
            poses[name] = {
                "tool_pose_xyz_m": [round(x, 5) for x in s["p"]],
                "tool_pose_theta_deg": [round(x, 3) for x in s["theta"]],
                "joints_deg": [round(x, 3) for x in s["joints"]],
                "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source": self.label,
            }
            with open(self.poses_path, "w") as f:
                yaml.safe_dump(poses, f, sort_keys=False)
            print(f"recorded '{name}': {poses[name]['tool_pose_xyz_m']}")
        finally:
            self.release_all()
            self.paused = False

    # ---------------- GUI ----------------
    def run_gui(self):
        # Letters went through the input method (ibus/XIM under XWayland) and arrived as
        # KeyPress keysym='??' keycode=0 (verified 2026-11-25) -> bypass input methods.
        os.environ["XMODIFIERS"] = "@im=none"
        root = tk.Tk()
        root.tk.call("tk", "useinputmethods", "-displayof", root, 0)
        root.title(f"Kinova jog [{self.label}]")
        # big, centred, on top, grabs focus: a small window at the screen edge got lost
        w, h = 900, 420
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 3}")
        root.attributes("-topmost", True)
        banner = tk.Label(root, font=("sans", 18, "bold"), fg="white", wraplength=w - 20)
        banner.pack(fill="x")
        txt = tk.Label(root, font=("monospace", 14), justify="left", anchor="nw")
        txt.pack(fill="both", expand=True, padx=12, pady=8)
        root.bind("<KeyPress>", self.on_press)
        root.bind("<KeyRelease>", lambda ev: self.on_release(ev, root))
        root.bind("<FocusOut>", self.release_all)
        root.bind("<Button-1>", lambda ev: root.focus_force())
        root.protocol("WM_DELETE_WINDOW", self.quit.set)
        # Tkinter swallows KeyboardInterrupt inside callbacks -> handle Ctrl+C explicitly
        signal.signal(signal.SIGINT, lambda *_: self.quit.set())
        root.after(300, root.focus_force)

        n_refresh = [0]

        def refresh():
            n_refresh[0] += 1
            focused = root.focus_get() is not None
            if DEBUG_KEYS and n_refresh[0] % 20 == 0:
                print(f"{time.perf_counter():.3f} refresh #{n_refresh[0]} focus={focused} "
                      f"held={self.held(time.perf_counter())} "
                      f"p={tuple(round(x, 4) for x in self.state['p']) if self.state else None} "
                      f"cmd={self.cmd}", flush=True)
            if self.quit.is_set():
                root.destroy()
                return
            with self.lock:
                s, v, bl = self.state, self.cmd, self.blocked
            if self.fault:
                status, color = f"FAULT (restart needed): {self.fault}", "#b00020"
            elif self.control_lost:
                status, color = ("УПРАВЛЕНИЕ ПЕРЕХВАЧЕНО ДРУГИМ КЛИЕНТОМ (Web App / геймпад / "
                                 "другая программа). Закройте его и нажмите Enter"), "#b00020"
            elif not focused:
                status, color = "NO FOCUS - click this window (keys ignored)", "#b00020"
            elif self.stop_latched:
                status, color = "STOPPED - release all keys", "#c77700"
            elif self.paused:
                status, color = "PAUSED (recording pose)", "#c77700"
            elif any(abs(c) > 0 for c in v):
                status, color = "MOVING", "#1565c0"
            else:
                status, color = ("ARMED - hold a key to move" if self.label == "ROBOT"
                                 else "DRY-RUN - hold a key to move"), "#2e7d32"
            banner.config(text=f"[{self.label}] {status}", bg=color)
            lines = [f"loop {self.loop_hz:.0f} Hz    speed {self.speed*100:.1f} cm/s    "
                     f"last key: {self.last_key}"]
            if s is not None:
                p = s["p"]
                inside = "inside" if self.box.contains(p) else "OUTSIDE"
                lines.append(f"tool  x={p[0]:+.4f}  y={p[1]:+.4f}  z={p[2]:+.4f} m   box: {inside}")
            lines.append(f"cmd   vx={v[0]*100:+.2f}  vy={v[1]*100:+.2f}  vz={v[2]*100:+.2f} cm/s")
            lines.append(f"blocked by box: {', '.join(bl) if bl else '-'}")
            lines.append("box   " + "  ".join(f"{a}[{l:.2f},{h:.2f}]" for a, l, h in
                                               zip("xyz", self.box.lo, self.box.hi)))
            lines.append("")
            lines.append("Up/Down: +X/-X   Left/Right: +Y/-Y   W/S: +Z/-Z")
            lines.append("Space: Stop   R: record pose   Q/Esc: quit   Enter: take control back")
            lines.append("C: capture calibration pair (calib_homography.py)")
            try:
                with open(CALIB_STATUS) as f:
                    lines.append("calib: " + f.read().strip()[:90])
            except OSError:
                pass
            txt.config(text="\n".join(lines))
            root.after(100, refresh)

        root.after(100, refresh)
        try:
            root.mainloop()
        finally:
            self.quit.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.1.10")
    ap.add_argument("--speed", type=float, default=0.015, help="m/s, clamped to [0.01, 0.02]")
    ap.add_argument("--box", default=os.path.join(ROOT, "config", "workspace.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="simulate, no robot connection")
    ap.add_argument("--sim-start", type=float, nargs=3, default=[0.09, 0.025, 0.06])
    ap.add_argument("--i-confirm-motion", action="store_true")
    ap.add_argument("--debug-keys", action="store_true", help="print every key event")
    a = ap.parse_args()
    global DEBUG_KEYS
    DEBUG_KEYS = a.debug_keys
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid> dumps stacks

    box = WorkspaceBox.from_yaml(a.box)
    speed = min(max(a.speed, SPEED_MIN), SPEED_MAX, box.max_speed)
    poses = os.path.join(ROOT, "config", "poses_dryrun.yaml" if a.dry_run else "poses.yaml")

    if a.dry_run:
        jog = Jog(SimRobot(a.sim_start), box, speed, poses, "DRY-RUN")
        th = threading.Thread(target=jog.control_loop, daemon=True)
        th.start()
        jog.run_gui()
        th.join(timeout=2)
        return

    if not a.i_confirm_motion:
        sys.exit("refused: real robot needs --i-confirm-motion (or use --dry-run)")
    from robt615.kortex_io import KortexIO
    with KortexIO(a.ip) as io:
        mode = io.servoing_mode()
        if mode != "SINGLE_LEVEL_SERVOING":
            sys.exit(f"refused: servoing mode is {mode}")
        st = io.clear_faults_if_any()
        print("arm state:", st, flush=True)
        if st == "ARMSTATE_IN_FAULT":
            sys.exit("refused: arm still in fault after ClearFaults()")
        jog = Jog(RealRobot(io), box, speed, poses, "ROBOT")
        th = threading.Thread(target=jog.control_loop, daemon=True)
        th.start()
        try:
            jog.run_gui()
        finally:
            jog.quit.set()
            th.join(timeout=3)
            if th.is_alive():
                print("control thread did not exit, sending Stop() from main thread")
                io.stop()


if __name__ == "__main__":
    main()
