#!/usr/bin/env python3
"""Real-time cube tracking: ZED -> detector -> homography -> [KF | raw] -> controller -> twist.

Controllers:  lqr_kf (LQR + Kalman), lqr_raw (LQR on raw detections), p_raw (P on raw detections)
Robot:        --virtual  : NO robot connection; a virtual robot (stage-2 FOPDT model with dead
                           time) is driven instead -> dry run of the whole real-time pipeline
              (default)  : the real arm (needs --i-confirm-motion); first moves to START with a
                           checked joint motion, then waits for Enter.
Safety (real and virtual): software box (lookahead filter), |v_xy| <= vmax (<= box.max_speed),
cube lost (no detection 0.3 s) -> zero command + Stop(), resumes after 0.5 s of stable detection;
watchdogs: pose-derived speed > vmax + 3 cm/s, joint speed > 30 deg/s, robot feedback older than
0.1 s, control period > 0.15 s -> Stop() and FAULT (latched). Space = STOP (Enter resumes),
Q = stop and quit, --duration limits the run. Stop() on every exit path.
z is held at the start height (P, clamp 1 cm/s); orientation is not commanded (angular = 0).

Logs: data/runs/<ts>_<controller>_<label>[_virtual]/control.csv, vision.csv, meta.yaml
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import threading
import time

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from robt615.control import AxisModel, LQRTracker, PTracker  # noqa: E402
from robt615.kalman import CubeEstimator  # noqa: E402
from robt615.safety import WorkspaceBox  # noqa: E402
from robt615.vision import RedCubeDetector, ZedCamera, apply_h, load_cfg  # noqa: E402

START = (0.34, -0.02, 0.22)
TS = 0.025
LOOKAHEAD = 0.15
KZ, VZ_MAX = 2.0, 0.01
LOST_RESUME_S = 0.5
Q5_MIN = 20.0             # deg: |q5| small = wrist singularity (q4, q6 can spin fast)
MAX_EST_JUMP = 0.05        # m between control ticks (25 ms) = 2 m/s: not a hand-moved cube
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
GUIDE_C = np.array([0.34, -0.02])          # centre of the calibrated region
# detections whose base-frame xy falls outside this box are ignored (calibrated region
# x 0.25-0.43, y -0.15..0.10 plus ~3 cm): 2026-11-28 a second person's hand at the foam edge
# was taken for the cube (xy ~(0.05, -0.10)) and the robot drove towards it.
DET_XY_BOX = ((0.22, 0.46), (-0.18, 0.13))
MODES = {"slow": {"target": 0.03, "vmax": 0.05}, "medium": {"target": 0.06, "vmax": 0.08},
         "step": {"target": None, "vmax": 0.05}}


def guide_points(kind, r=0.04):
    """Guide shapes in base xy (drawn on the camera image through the homography)."""
    if kind == "circle":
        a = np.linspace(0, 2 * np.pi, 120)
        return [np.c_[GUIDE_C[0] + r * np.cos(a), GUIDE_C[1] + r * np.sin(a)]], []
    if kind == "line":
        return [np.array([GUIDE_C + [-0.05, 0.0], GUIDE_C + [0.05, 0.0]])], []
    if kind == "steps":
        d = np.array([1.0, -1.0]) / np.sqrt(2)
        return [], [("A", GUIDE_C - d * 0.04), ("B", GUIDE_C + d * 0.04)]
    return [], []


def cfg(name):
    return load_cfg(os.path.join(ROOT, "config", name))


# --------------------------------------------------------------------------- robots
class VirtualRobot:
    """Stage-2 'moving' FOPDT per axis (dead time + tau + K), z: pure integrator. Real time."""

    def __init__(self, p0):
        pm = cfg("plant_model.yaml")["moving"]
        self.tau = np.array([pm["x"]["tau"], pm["y"]["tau"], 0.05])
        self.K = np.array([pm["x"]["K"], pm["y"]["K"], 1.0])
        self.L = np.array([pm["x"]["L"], pm["y"]["L"], 0.06])
        self.p, self.v = np.array(p0, float), np.zeros(3)
        self.hist = [(-1e9, np.zeros(3))]
        self.t = time.perf_counter()
        self.lock = threading.Lock()

    def _advance(self, now):
        dt = 0.001
        while self.t < now:
            h = min(dt, now - self.t)
            uin = np.zeros(3)
            for a in range(3):
                for tc, u in reversed(self.hist):
                    if tc + self.L[a] <= self.t:
                        uin[a] = u[a]
                        break
            self.v += h * (self.K * uin - self.v) / self.tau
            self.p += h * self.v
            self.t += h
        if len(self.hist) > 200:
            self.hist = self.hist[-100:]

    def state(self):
        with self.lock:
            now = time.perf_counter()
            self._advance(now)
            return now, self.p.copy(), 0.0

    def pose_speed(self):
        return float(np.linalg.norm(self.v))

    def joints(self):
        return (np.nan,) * 6

    def joint_speed(self):
        return 0.0

    def send(self, v):
        with self.lock:
            self._advance(time.perf_counter())
            self.hist.append((time.perf_counter(), np.array(v, float)))
            time.sleep(0.012)      # mimic the blocking twist RPC (~12 ms mean in stage 2)

    def stop(self):
        self.send((0.0, 0.0, 0.0))

    def close(self):
        pass


class RealRobot:
    def __init__(self):
        from robt615.kortex_io import FeedbackLogger, KortexIO
        self.io = KortexIO().__enter__()
        self.lg = FeedbackLogger().start()

    def state(self):
        r = self.lg.latest()
        return r[0], np.array(r[1:4]), r[7]

    def joints(self):
        return self.lg.latest()[8]

    def joint_speed(self):
        return self.lg.joint_speed(0.08)

    def pose_speed(self):
        return self.lg.pose_speed(0.1)

    def send(self, v):
        self.io.send_twist(*v)

    def stop(self):
        self.io.stop()

    def close(self):
        try:
            self.io.stop()
        finally:
            self.lg.stop()
            self.io.__exit__(None, None, None)


# --------------------------------------------------------------------------- vision
class Vision:
    def __init__(self, cam_latency):
        self.zcfg = cfg("zed.yaml")
        self.H = np.array(cfg("homography.yaml")["H_pixel_to_base_xy"])
        k = cfg("kalman.yaml")
        self.est = CubeEstimator(k["q_m2_s3"], tuple(k["r_xy_m"]), k["gate_chi2"], k["max_rejects"],
                                 k["lost_timeout_s"], k.get("gate_min_m", 0.05), k.get("spike_guard_m", 0.002))
        self.cam_latency = cam_latency
        # event time = buffer timestamp + offset; stage 2b: motion->read 13.3 ms, read-buffer 16.3 ms
        self.buf_offset = 0.0163 - cam_latency
        self.det = RedCubeDetector(self.zcfg)
        self.cam = ZedCamera(self.zcfg).start()
        self.lock = threading.Lock()
        self.frame, self.last_det = None, None
        self.last_px = None
        self.log = []
        self._run = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _valid_px(self, u, v):
        x, y = apply_h(self.H, u, v)
        (x0, x1), (y0, y1) = DET_XY_BOX
        return x0 <= x <= x1 and y0 <= y <= y1

    def _loop(self):
        last = -1
        while self._run:
            f, t_frame, seq, t_buf = self.cam.frame_ts()
            if seq == last:
                time.sleep(0.001)
                continue
            last = seq
            d = self.det.detect(f, near=self.last_px, valid=self._valid_px)
            self.last_px = (d.u, d.v) if d else self.last_px
            t_det = time.perf_counter()
            t_meas = t_buf + self.buf_offset
            with self.lock:
                if d:
                    xy = np.array(apply_h(self.H, d.u, d.v))
                    st = self.est.detection(t_meas, xy)
                else:
                    xy = (np.nan, np.nan)
                    st = self.est.detection(t_meas, None)
                self.frame, self.last_det = f, d
            self.log.append((t_frame, t_buf, t_det, d.u if d else np.nan, d.v if d else np.nan, xy[0], xy[1], st))

    def estimate(self, now, mode):
        """-> (cube (x, y, vx, vy) at 'now' or None, lost flag)"""
        with self.lock:
            return self.est.estimate(now, mode)

    def stop(self):
        self._run = False
        self.th.join(timeout=1)
        self.cam.stop()


class VirtualCubeVision:
    """Programmed cube on the REAL robot (stage 5): detections are synthesised from an exact
    trajectory with the measured camera properties (fps ~46 with jitter, 13 ms + 5 ms latency,
    white noise, single/double-frame glitches) and fed into the same CubeEstimator / raw history
    as real detections. The ZED is opened only for the picture in the window. The true cube
    position is available for the log (true_at)."""

    NOISE = (0.00015, 0.00035)          # m, x / y white noise (live static cube: y noisier)
    P_GLITCH1, P_GLITCH2 = 0.01, 0.003  # per frame: 1-frame / 2-frame glitch probability

    def __init__(self, kind, cam_latency, seed=0):
        from robt615 import trajectories as tr
        k = cfg("kalman.yaml")
        self.est = CubeEstimator(k["q_m2_s3"], tuple(k["r_xy_m"]), k["gate_chi2"], k["max_rejects"],
                                 k["lost_timeout_s"], k.get("gate_min_m", 0.05), k.get("spike_guard_m", 0.002))
        self.H = np.array(cfg("homography.yaml")["H_pixel_to_base_xy"])
        self.kind = kind
        if kind == "circle3":
            self.traj = tr.circle(0.03, 0.04, t_start=0.0)
        elif kind == "circle6":
            self.traj = tr.circle(0.06, 0.04, t_start=0.0)
        elif kind == "step8":
            # A <-> B (8 cm) every 4 s from t = 2 s. Each jump is a fast but physical move: 0.3 s
            # minimum-jerk (peak ~40 cm/s, like a quick hand move). An instantaneous teleport
            # (first version, 2026-11-26) tripped the 5 cm/tick estimate-jump safety -> "lost".
            d = np.array([1.0, -1.0]) / np.sqrt(2)
            A, B = tr.CENTRE.copy(), tr.CENTRE + d * 0.08
            T_MOVE = 0.3

            def step_traj(t):
                if t < 2.0:
                    return A
                k, tau = int((t - 2.0) // 4.0), (t - 2.0) % 4.0
                src, dst = (A, B) if k % 2 == 0 else (B, A)
                s_ = min(1.0, tau / T_MOVE)
                s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
                return src + (dst - src) * s_
            self.traj = step_traj
        else:
            raise ValueError(kind)
        self.rng = np.random.default_rng(seed)
        self.latency = cam_latency + 0.005
        self.t0 = None                   # set by the controller at the first start
        self.lock = threading.Lock()
        self.frame, self.last_det = None, None
        self.log = []
        try:
            self.cam = ZedCamera(cfg("zed.yaml")).start()
        except Exception as e:  # noqa: BLE001
            print("ZED not available for display:", e)
            self.cam = None
        self._run = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def true_at(self, t):
        return np.asarray(self.traj(0.0 if self.t0 is None else max(0.0, t - self.t0)), float)

    def _loop(self):
        t_cap = time.perf_counter()
        pending = []                     # (t_avail, t_cap, z)
        glitch_left, glitch_off = 0, np.zeros(2)
        while self._run:
            now = time.perf_counter()
            while t_cap <= now:
                z = self.true_at(t_cap) + self.rng.normal(0, 1, 2) * self.NOISE
                if glitch_left == 0:
                    u = self.rng.random()
                    if u < self.P_GLITCH1 + self.P_GLITCH2:
                        glitch_left = 1 if u < self.P_GLITCH1 else 2
                        ang = self.rng.uniform(0, 2 * np.pi)
                        glitch_off = self.rng.uniform(0.003, 0.025) * np.array([0.4 * np.cos(ang), np.sin(ang)])
                if glitch_left:
                    z = z + glitch_off
                    glitch_left -= 1
                pending.append((t_cap + self.latency, t_cap, z))
                t_cap += 1.0 / 46.0 + self.rng.normal(0, 0.002)
            while pending and pending[0][0] <= now:
                _, tc, z = pending.pop(0)
                with self.lock:
                    st = self.est.detection(tc, z)
                    if self.cam is not None:
                        self.frame = self.cam.frame()[0]
                    elif self.frame is None:      # ZED busy/absent: plain background for the window
                        self.frame = np.full((720, 1280, 3), 70, np.uint8)
                tr_ = self.true_at(tc)
                self.log.append((tc, tc, time.perf_counter(), np.nan, np.nan, z[0], z[1], st, tr_[0], tr_[1]))
            time.sleep(0.001)

    def estimate(self, now, mode):
        with self.lock:
            return self.est.estimate(now, mode)

    def stop(self):
        self._run = False
        self.th.join(timeout=1)
        if self.cam is not None:
            self.cam.stop()


# --------------------------------------------------------------------------- control
class Controller:
    def __init__(self, a, box, robot, vision):
        self.a, self.box, self.robot, self.vision = a, box, robot, vision
        pm = cfg("plant_model.yaml")["moving"]
        models = {k: AxisModel(pm[k]["tau"], pm[k]["K"], pm[k]["L"]) for k in ("x", "y")}
        if a.controller == "p_raw":
            self.ctrl, self.mode = PTracker(a.kp, a.vmax), "raw"
        else:
            qe, qw, r = 1 / (a.emax / 1000) ** 2, a.rho / 0.05 ** 2, 1 / 0.05 ** 2
            self.ctrl = LQRTracker(models, TS, qe, qw, r, a.vmax)
            self.mode = "kf" if a.controller == "lqr_kf" else "raw"
        self.state = "WAIT"          # WAIT -> RUN <-> LOST / STOPPED ; FAULT
        self.fault = None
        self.req = None               # "start" | "stop" | "quit"
        self.log = []
        self.z_ref = None
        self.seen_since = None
        self.t_run0 = None
        self.quit = threading.Event()
        self.last = {}
        self.prev_cube = None

    def _send(self, v):
        t0 = time.perf_counter()
        self.robot.send(v)
        return time.perf_counter() - t0

    def _stop(self):
        try:
            self.robot.stop()
        except Exception as e:  # noqa: BLE001
            print("Stop() failed:", e, flush=True)

    def trip(self, why):
        if self.fault is None:
            self.fault = why
            print("FAULT:", why, flush=True)
        self.state = "FAULT"
        self._stop()

    def loop(self):
        a = self.a
        nxt = time.perf_counter()
        t_prev = None
        try:
            while not self.quit.is_set():
                tick = time.perf_counter()
                period = tick - t_prev if t_prev else TS
                t_prev = tick
                t_fb, p, qd = self.robot.state()
                if self.z_ref is None:
                    self.z_ref = p[2]
                cube, lost = self.vision.estimate(tick, self.mode)
                if cube is not None and self.prev_cube is not None and \
                        np.hypot(*(cube[:2] - self.prev_cube[:2])) > MAX_EST_JUMP:
                    print(f"cube estimate jumped {np.hypot(*(cube[:2] - self.prev_cube[:2]))*1000:.0f} mm "
                          f"in one tick -> treated as lost", flush=True)
                    cube, lost = None, True
                self.prev_cube = cube
                req, self.req = self.req, None
                if req == "quit":
                    break
                # watchdogs
                if self.state not in ("FAULT",):
                    if tick - t_fb > 0.1:
                        self.trip(f"robot feedback stale {tick - t_fb:.3f} s")
                    elif self.robot.pose_speed() > a.vmax + 0.03:
                        self.trip(f"tool speed {self.robot.pose_speed():.3f} m/s")
                    elif self.robot.joint_speed() > 30.0:
                        self.trip(f"joint speed {self.robot.joint_speed():.1f} deg/s (from joint positions)")
                    elif abs((self.robot.joints()[4] + 180.0) % 360.0 - 180.0) < Q5_MIN:
                        self.trip(f"wrist near singularity: q5 = {self.robot.joints()[4]:.1f} deg")
                    elif period > 0.15 and self.state == "RUN":
                        self.trip(f"control period {period:.3f} s")
                    elif self.t_run0 and a.duration and tick - self.t_run0 > a.duration:
                        print("duration reached", flush=True)
                        self._stop()
                        self.state = "DONE"
                # state machine
                if req == "stop" and self.state in ("RUN", "LOST", "WAIT"):
                    self._stop()
                    self.state = "STOPPED"
                elif req == "start" and self.state in ("WAIT", "STOPPED"):
                    self.state = "RUN"
                    self.ctrl.reset(p[:2])
                    if self.t_run0 is None:
                        self.t_run0 = tick
                        if hasattr(self.vision, "t0"):
                            self.vision.t0 = tick
                if self.state == "RUN" and lost:
                    self.state = "LOST"
                    self.seen_since = None
                    self._stop()
                    print(f"cube lost at t={tick - (self.t_run0 or tick):.2f} s -> stop", flush=True)
                elif self.state == "LOST" and not lost:
                    self.seen_since = self.seen_since or tick
                    if tick - self.seen_since >= LOST_RESUME_S:
                        self.state = "RUN"
                        self.ctrl.reset(p[:2])
                        print("cube back -> resume", flush=True)
                elif self.state == "LOST":
                    self.seen_since = None
                # command
                u_xy, sat, blocked = np.zeros(2), False, []
                if self.state == "RUN":
                    u_xy, sat = self.ctrl.step(p[:2], cube)
                vz = float(np.clip(KZ * (self.z_ref - p[2]), -VZ_MAX, VZ_MAX)) if self.state == "RUN" else 0.0
                v = (float(u_xy[0]), float(u_xy[1]), vz)
                (vx, vy, vz), blocked = self.box.filter_velocity(p, v, LOOKAHEAD)
                rpc = 0.0
                if self.state in ("RUN",):
                    rpc = self._send((vx, vy, vz))
                elif self.state in ("WAIT", "STOPPED", "LOST", "DONE"):
                    rpc = self._send((0.0, 0.0, 0.0))
                t_run = tick - self.t_run0 if self.t_run0 else -1.0
                c = cube if cube is not None else np.full(4, np.nan)
                self.last = {"p": p, "cube": c, "u": (vx, vy), "sat": sat, "blocked": blocked, "t_run": t_run}
                self.log.append((tick, t_run, self.state, p[0], p[1], p[2], c[0], c[1], c[2], c[3],
                                 u_xy[0], u_xy[1], vx, vy, vz, int(sat), "".join(blocked), int(lost),
                                 period, rpc, time.perf_counter() - tick, qd, *self.robot.joints(),
                                 *(self.vision.true_at(tick) if hasattr(self.vision, "true_at") else (np.nan, np.nan))))
                if self.state == "DONE":
                    break
                nxt += TS
                rest = nxt - time.perf_counter()
                if rest > 0:
                    time.sleep(rest)
                else:
                    nxt = time.perf_counter()
        except BaseException as e:
            print("control loop exception:", repr(e), flush=True)
            raise
        finally:
            self._stop()
            self.quit.set()


class WristRecorder:
    """--extra-video: records the wrist camera (looking down from the gripper) to wrist.mp4 at 15 fps."""

    def __init__(self, path):
        self.path, self._run, self.n = path, False, 0

    def start(self):
        wc = cfg("wrist_cam.yaml")
        self.cap = cv2.VideoCapture(wc["device"], cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("wrist camera not available")
        self._run = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        return self

    def _loop(self):
        vw, nxt = None, None
        while self._run:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.perf_counter()
            if vw is None:
                vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (f.shape[1], f.shape[0]))
                nxt = now
            while now >= nxt:
                vw.write(f)
                self.n += 1
                nxt += 1.0 / 15.0
        if vw is not None:
            vw.release()
        self.cap.release()

    def stop(self):
        self._run = False
        if hasattr(self, "th"):
            self.th.join(timeout=2)


# --------------------------------------------------------------------------- GUI
def run_gui(ctl, vision, a, out=None):
    H = vision.H
    Hinv = np.linalg.inv(H)
    font, fontb = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 28)
    fontbig = ImageFont.truetype(FONT_B, 40)
    to_px = lambda xy: tuple(int(round(c)) for c in (lambda q: (q[0] / q[2], q[1] / q[2]))(Hinv @ np.array([xy[0], xy[1], 1.0])))
    polys, marks = guide_points(a.guide, a.guide_r)
    polys_px = [np.array([to_px(q) for q in poly], np.int32) for poly in polys]
    marks_px = [(name, to_px(q)) for name, q in marks]
    target = MODES[a.mode]["target"] if a.mode else None
    spd_hist = []
    # media for the report/presentation: window video (15 fps) + snapshots at 3/8/15 s of tracking
    rec = {"writer": None, "next_t": 0.0, "snaps": [3.0, 8.0, 15.0], "ok": out is not None,
           "clean": None, "wrist": None, "extra": bool(getattr(a, "extra_video", False)) and out is not None}
    win = f"track [{a.controller}{' VIRTUAL' if a.virtual else ' ROBOT'}]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    colors = {"WAIT": (46, 125, 50), "RUN": (21, 101, 192), "LOST": (199, 119, 0), "STOPPED": (199, 119, 0),
              "FAULT": (176, 0, 32), "DONE": (46, 125, 50)}
    texts = {"WAIT": "Enter — старт слежения", "RUN": "СЛЕЖЕНИЕ   Пробел = СТОП",
             "LOST": "кубик потерян — робот стоит", "STOPPED": "СТОП. Enter — продолжить, Q — выход",
             "FAULT": "АВАРИЯ: ", "DONE": "время вышло. Q — выход"}
    while not ctl.quit.is_set():
        with vision.lock:
            f = None if vision.frame is None else vision.frame.copy()
            d = vision.last_det
        if f is None:
            time.sleep(0.02)
            continue
        L = ctl.last
        raw_frame = f.copy() if rec["extra"] else None
        for poly in polys_px:
            cv2.polylines(f, [poly], poly.shape[0] > 2, (255, 255, 0), 2, cv2.LINE_AA)
        for name, (mu, mv) in marks_px:
            cv2.circle(f, (mu, mv), 22, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(f, name, (mu - 9, mv + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        if d:
            cv2.drawMarker(f, (int(d.u), int(d.v)), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
        if hasattr(vision, "true_at"):           # programmed cube: draw its true position
            tc = vision.true_at(time.perf_counter())
            cv2.drawMarker(f, to_px(tc), (0, 255, 255), cv2.MARKER_SQUARE, 26, 3)
        if L:
            g = Hinv @ np.array([L["p"][0], L["p"][1], 1.0])
            cv2.drawMarker(f, (int(g[0] / g[2]), int(g[1] / g[2])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 26, 2)
            if np.isfinite(L["cube"][0]):
                k = Hinv @ np.array([L["cube"][0], L["cube"][1], 1.0])
                cv2.circle(f, (int(k[0] / k[2]), int(k[1] / k[2])), 8, (255, 0, 255), 2)
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im)
        st = ctl.state
        dr.rectangle([0, 0, im.width, 46], fill=colors.get(st, (0, 0, 0)))
        dr.text((12, 8), f"[{a.controller}{', ВИРТУАЛЬНЫЙ робот' if a.virtual else ''}] " + texts.get(st, st)
                + (ctl.fault or "" if st == "FAULT" else ""), font=fontb, fill=(255, 255, 255))
        if L:
            e = np.hypot(L["p"][0] - L["cube"][0], L["p"][1] - L["cube"][1]) * 1000 if np.isfinite(L["cube"][0]) else np.nan
            lines = [f"t {L['t_run']:5.1f} s   ошибка {e:5.1f} мм   |u| {np.hypot(*L['u'])*100:4.1f} см/с"
                     f"{'  НАСЫЩЕНИЕ' if L['sat'] else ''}{'  коробка: ' + ''.join(L['blocked']) if L['blocked'] else ''}",
                     f"гриппер ({L['p'][0]:.3f}, {L['p'][1]:+.3f}, {L['p'][2]:.3f})   "
                     f"кубик ({L['cube'][0]:.3f}, {L['cube'][1]:+.3f})   vmax {a.vmax*100:.0f} см/с",
                     "зелёный + детекция, фиолетовый ○ оценка кубика, красный × проекция гриппера"]
            for i, t_ in enumerate(lines):
                dr.text((12, 54 + 28 * i), t_, font=font, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
            # live cube speed (KF velocity, 0.3 s average) with target band
            now = time.perf_counter()
            # display always uses the KF velocity (runs in the background in every mode); the raw
            # finite difference used by *_raw controllers jumps +-1 cm/s on a still cube
            with vision.lock:
                kf_lost = vision.est.lost(now)
                ks = None if vision.est.kf.s is None else vision.est.kf.s.copy()
            if ks is not None and not kf_lost:
                spd_hist.append((now, float(np.hypot(ks[2], ks[3]))))
            spd_hist[:] = [x for x in spd_hist if now - x[0] < 0.3]
            spd = np.mean([x[1] for x in spd_hist]) if spd_hist else np.nan
            if target:
                col = ((46, 160, 67) if abs(spd - target) <= 0.3 * target else
                       (220, 120, 0) if spd < target else (200, 30, 30))
            else:
                col = (200, 30, 30) if spd > a.vmax else (255, 255, 255)
            y0 = im.height - 110
            label = (f"кубик {spd*100:4.1f} см/с" if np.isfinite(spd) else "кубик — см/с") + (f"   цель {target*100:.0f}" if target else
                                                    ("   скачок A↔B" if a.mode == "step" else ""))
            dr.rectangle([0, y0 - 10, max(560, int(dr.textlength(label, font=fontbig)) + 28), im.height], fill=(0, 0, 0))
            dr.text((14, y0), label, font=fontbig, fill=col)
            bx0, bx1, by = 14, 540, y0 + 62
            scale = lambda v: bx0 + (bx1 - bx0) * min(v, 0.10) / 0.10
            dr.rectangle([bx0, by, bx1, by + 22], outline=(200, 200, 200))
            if np.isfinite(spd):
                dr.rectangle([bx0, by, scale(spd), by + 22], fill=col)
            if target:
                dr.rectangle([scale(0.7 * target), by - 4, scale(1.3 * target), by + 26], outline=(46, 160, 67), width=3)
            dr.line([scale(a.vmax), by - 8, scale(a.vmax), by + 30], fill=(255, 60, 60), width=3)
            dr.text((bx0, by + 24), "0", font=font, fill=(200, 200, 200))
            dr.text((scale(a.vmax) - 30, by + 24), f"лимит {a.vmax*100:.0f}", font=font, fill=(255, 90, 90))
            dr.text((bx1 - 70, by + 24), "10 см/с", font=font, fill=(200, 200, 200))
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        cv2.imshow(win, bgr)
        if rec["ok"] and L and L["t_run"] >= 0:
            try:
                now_m = time.perf_counter()
                if rec["writer"] is None:
                    os.makedirs(out, exist_ok=True)
                    rec["writer"] = cv2.VideoWriter(os.path.join(out, "window.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                    15.0, (bgr.shape[1], bgr.shape[0]))
                    if rec["extra"]:
                        rec["clean"] = cv2.VideoWriter(os.path.join(out, "zed_clean.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                       15.0, (raw_frame.shape[1], raw_frame.shape[0]))
                        try:
                            rec["wrist"] = WristRecorder(os.path.join(out, "wrist.mp4")).start()
                        except Exception as e:  # noqa: BLE001
                            print("wrist video disabled:", e, flush=True)
                if rec["next_t"] == 0.0:
                    rec["next_t"] = now_m
                while now_m >= rec["next_t"]:          # duplicate frames -> real-time playback
                    rec["writer"].write(bgr)
                    if rec["clean"] is not None and raw_frame is not None:
                        rec["clean"].write(raw_frame)
                    rec["next_t"] += 1.0 / 15.0
                if rec["snaps"] and L["t_run"] >= rec["snaps"][0]:
                    cv2.imwrite(os.path.join(out, f"snap_{rec['snaps'][0]:04.1f}s.jpg"), bgr,
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                    rec["snaps"].pop(0)
            except Exception as e:  # noqa: BLE001  (media must never break tracking)
                print("recording disabled:", e, flush=True)
                rec["ok"] = False
        if a.save_frame and L and L["t_run"] > 3.0 and not getattr(a, "_saved", False):
            cv2.imwrite(a.save_frame, cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
            a._saved = True
        k = cv2.waitKeyEx(30)
        if k == -1:
            continue
        k &= 0xFFFFF
        if k == 32:
            ctl.req = "stop"
        elif k in (13, 10, 141):
            ctl.req = "start"
        elif k in (ord("q"), ord("Q"), 27, 1081, 1049):
            ctl.req = "quit"
            ctl.quit.set()
    if rec["writer"] is not None:
        rec["writer"].release()
    if rec["clean"] is not None:
        rec["clean"].release()
    if rec["wrist"] is not None:
        rec["wrist"].stop()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["lqr_kf", "lqr_raw", "p_raw"], default="lqr_kf")
    ap.add_argument("--emax", type=float, default=3.0, help="LQR Q weight: e_max [mm]")
    ap.add_argument("--rho", type=float, default=0.0)
    ap.add_argument("--kp", type=float, default=15.0)
    ap.add_argument("--vmax", type=float, default=None, help="default 0.05, or from --mode")
    ap.add_argument("--mode", choices=list(MODES), default=None,
                    help="experiment mode: target cube speed shown in the window + vmax (slow 3/5, medium 6/8, step -/5 cm/s)")
    ap.add_argument("--guide", choices=["circle", "line", "steps", "none"], default="none",
                    help="guide drawn on the camera image (base-frame shape through the homography)")
    ap.add_argument("--guide-r", type=float, default=0.04, help="guide circle radius [m] (max ~0.09: calibrated region)")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--label", default="test")
    ap.add_argument("--virtual", action="store_true", help="dry run: virtual robot, no connection")
    ap.add_argument("--i-confirm-motion", action="store_true")
    ap.add_argument("--autostart", action="store_true", help="virtual only: start tracking immediately")
    ap.add_argument("--no-log", action="store_true", help="do not save anything (demo / practice run)")
    ap.add_argument("--vcube", choices=["circle3", "circle6", "step8"], default=None,
                    help="programmed (virtual) cube with synthetic camera measurements; robot is real unless --virtual")
    ap.add_argument("--seed", type=int, default=0, help="noise seed for --vcube")
    ap.add_argument("--extra-video", action="store_true", help="also record clean ZED video + wrist camera video")
    ap.add_argument("--save-frame", default=None, help="debug: save one rendered window frame (t_run > 3 s)")
    a = ap.parse_args()
    if a.autostart and not (a.virtual or (a.vcube and a.i_confirm_motion)):
        sys.exit("refused: --autostart needs --virtual, or --vcube with --i-confirm-motion (programmed cube series)")
    box = WorkspaceBox.from_yaml(os.path.join(ROOT, "config", "workspace.yaml"))
    if a.vmax is None:
        a.vmax = MODES[a.mode]["vmax"] if a.mode else 0.05
    a.vmax = min(a.vmax, box.max_speed)
    if not a.virtual and not a.i_confirm_motion:
        sys.exit("refused: real robot needs --i-confirm-motion (or use --virtual)")
    cam_lat = cfg("camera_delay.yaml")["motion_to_frame_s"]
    tag = time.strftime("%Y%m%d_%H%M%S") + f"_{a.controller}_{a.label}" + ("_virtual" if a.virtual else "")
    out = os.path.join(ROOT, "data", "runs", tag)     # created only when saving (refused starts leave nothing)

    if a.virtual:
        robot = VirtualRobot(START)
    else:
        import subprocess
        busy = subprocess.run(["ss", "-tnp"], capture_output=True, text=True).stdout
        if "192.168.1.10:10000" in busy:
            sys.exit("refused: another client is connected to the robot")
        from move_to_pose import MoveRefused, move_checked
        from robt615.kortex_io import KortexIO
        with KortexIO() as io:
            if io.servoing_mode() != "SINGLE_LEVEL_SERVOING":
                sys.exit("refused: servoing mode")
            print("arm state:", io.clear_faults_if_any())
            try:
                r = move_checked(io, box, START, None, 8.0, True, print)
            except MoveRefused as e:
                sys.exit(f"refused: {e}")
            if not r["ok"]:
                sys.exit("could not reach START")
        robot = RealRobot()
    vision = VirtualCubeVision(a.vcube, cam_lat, a.seed) if a.vcube else Vision(cam_lat)
    ctl = Controller(a, box, robot, vision)
    if a.autostart:
        time.sleep(1.0)            # let the KF initialise
        ctl.req = "start"
    th = threading.Thread(target=ctl.loop, daemon=True)
    th.start()
    try:
        run_gui(ctl, vision, a, None if a.no_log else out)
    finally:
        ctl.quit.set()
        th.join(timeout=3)
        try:
            robot.stop()
        except Exception as e:  # noqa: BLE001
            print("final Stop() failed:", e)
        robot.close()
        vision.stop()
        if a.no_log:
            print(f"--no-log: nothing saved ({len(ctl.log)} control ticks); fault: {ctl.fault}")
            return
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "control.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "t_run", "state", "px", "py", "pz", "cx", "cy", "cvx", "cvy", "ux_ctrl", "uy_ctrl",
                        "vx", "vy", "vz", "sat", "box_blocked", "lost", "period", "rpc", "compute",
                        "qd_max", "q1", "q2", "q3", "q4", "q5", "q6", "true_cx", "true_cy"])
            w.writerows(ctl.log)
        with open(os.path.join(out, "vision.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_frame", "t_buf", "t_det", "u", "v", "x", "y", "kf_status"]
                       + (["true_x", "true_y"] if a.vcube else []))
            w.writerows(vision.log)
        meta = {k: v for k, v in vars(a).items()}
        meta.update({"start": list(START), "Ts": TS, "cam_latency": cam_lat, "fault": ctl.fault,
                     "lqr_cfg": cfg("lqr.yaml")["weights"], "kalman": cfg("kalman.yaml"),
                     "plant_model": cfg("plant_model.yaml")["moving"]})
        with open(os.path.join(out, "meta.yaml"), "w") as f:
            yaml.safe_dump(meta, f, sort_keys=False)
        per = np.array([r[18] for r in ctl.log[5:]]) if len(ctl.log) > 10 else np.array([np.nan])
        print(f"saved {out}: {len(ctl.log)} control ticks (period mean {np.nanmean(per)*1000:.1f} ms, "
              f"max {np.nanmax(per)*1000:.1f} ms), {len(vision.log)} frames; fault: {ctl.fault}")


if __name__ == "__main__":
    main()
