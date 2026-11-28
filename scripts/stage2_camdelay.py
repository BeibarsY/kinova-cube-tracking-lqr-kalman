#!/usr/bin/env python3
"""Stage 2b: ZED latency = time from a physical motion to the frame being available in Python
(ZedCamera thread timestamps a frame when cap.read() returns).

1. Arm at START; short +x/-x motion while buffering frames -> motion-energy map -> pick a
   textured patch on the moving gripper as template.
2. Steps (+-2 cm/s, 1.5 s) in x then y while recording frame crops + 250 Hz encoder poses.
3. Template tracking (sub-pixel) -> (u, v)(t_frame). For each candidate delay d, fit
   u ~ a1*x(t-d) + a2*y(t-d) + a0 (and v) by least squares; d* = argmin residual.
Also times the red-cube detector on full frames (processing part of the vision latency).
Output: config/camera_delay.yaml, data/ident/camdelay_<ts>.npz + plot.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from move_to_pose import MoveRefused, move_checked  # noqa: E402
from robt615.kortex_io import FeedbackLogger, KortexIO  # noqa: E402
from robt615.safety import WorkspaceBox  # noqa: E402
from robt615.vision import RedCubeDetector, ZedCamera, load_cfg  # noqa: E402

START = (0.34, -0.02, 0.22)
THETA = (180.0, 0.0, 0.0)
DT = 0.025
TPL = 48          # template size (full-res px)
SEARCH = 60       # search margin around the previous match (px)


class Recorder:
    """Polls the camera thread and keeps every new frame (gray, optional crop) + timestamp."""

    def __init__(self, cam, crop=None):
        self.cam, self.crop = cam, crop
        self.frames, self.ts = [], []
        self._run = False

    def start(self):
        self._run = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _loop(self):
        last = -1
        while self._run:
            f, t, s = self.cam.frame()
            if s != last:
                last = s
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                if self.crop:
                    x0, y0, x1, y1 = self.crop
                    g = g[y0:y1, x0:x1].copy()
                self.frames.append(g)
                self.ts.append(t)
            time.sleep(0.001)

    def stop(self):
        self._run = False
        self._th.join(timeout=2)


def run_twist(io, lg, box, profile, total):
    """profile(t) -> (vx, vy); box-filtered; watchdog on pose speed / joint speed."""
    t0 = time.perf_counter()
    try:
        while True:
            tick = time.perf_counter()
            t = tick - t0
            if t > total:
                break
            row = lg.latest()
            if lg.pose_speed(0.1) > 0.05 or row[7] > 20 or tick - row[0] > 0.1:
                print("WATCHDOG STOP")
                break
            vx, vy = profile(t)
            (vx, vy, _), _ = box.filter_velocity(row[1:4], (vx, vy, 0.0), 0.15)
            io.send_twist(vx, vy, 0.0)
            rest = DT - (time.perf_counter() - tick)
            if rest > 0:
                time.sleep(rest)
    finally:
        io.stop()


def steps_profile(axis, amp=0.02, ton=1.5, toff=1.0, reps=3, lead=0.5):
    seq = []
    t = lead
    for _ in range(reps):
        for v, d in ((amp, ton), (0.0, toff), (-amp, ton), (0.0, toff)):
            seq.append((t, v)); t += d

    def f(tt):
        v = 0.0
        for ts, vv in seq:
            if tt >= ts:
                v = vv
        return (v, 0.0) if axis == "x" else (0.0, v)
    return f, t + 0.5


def find_template(frames):
    f0 = frames[0].astype(np.float32)
    energy = np.zeros_like(f0)
    for f in frames[1:]:
        energy += np.abs(f.astype(np.float32) - f0)
    energy = cv2.GaussianBlur(energy, (31, 31), 0)
    thr = energy.max() * 0.3
    mask = (energy > thr).astype(np.uint8)
    gx = cv2.Sobel(f0, cv2.CV_32F, 1, 0); gy = cv2.Sobel(f0, cv2.CV_32F, 0, 1)
    grad = cv2.boxFilter(np.hypot(gx, gy), -1, (TPL, TPL))
    score = grad * mask * (energy / energy.max())
    h = TPL // 2
    score[:h + SEARCH, :] = 0; score[-h - SEARCH:, :] = 0; score[:, :h + SEARCH] = 0; score[:, -h - SEARCH:] = 0
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    return int(cx), int(cy), energy


def track(frames, cx, cy):
    h = TPL // 2
    tpl = frames[0][cy - h:cy + h, cx - h:cx + h].astype(np.float32)
    out, px, py = [], cx, cy
    for f in frames:
        x0, y0 = max(0, int(px) - h - SEARCH), max(0, int(py) - h - SEARCH)
        win = f[y0:int(py) + h + SEARCH, x0:int(px) + h + SEARCH].astype(np.float32)
        r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        lx, ly = loc
        dx = dy = 0.0
        if 0 < lx < r.shape[1] - 1:
            a, b, c = r[ly, lx - 1], r[ly, lx], r[ly, lx + 1]
            dx = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
        if 0 < ly < r.shape[0] - 1:
            a, b, c = r[ly - 1, lx], r[ly, lx], r[ly + 1, lx]
            dy = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
        px, py = x0 + lx + dx + h, y0 + ly + dy + h
        out.append((px, py, mx))
    return np.array(out)


def estimate_delay(t_img, uv, fb):
    best, curve = None, []
    for d_ms in range(0, 301):
        d = d_ms / 1000
        X = np.c_[np.interp(t_img - d, fb[:, 0], fb[:, 1]), np.interp(t_img - d, fb[:, 0], fb[:, 2]),
                  np.ones(len(t_img))]
        sse = 0.0
        for j in (0, 1):
            coef, res, *_ = np.linalg.lstsq(X, uv[:, j], rcond=None)
            sse += float(np.sum((X @ coef - uv[:, j]) ** 2))
        curve.append((d_ms, sse))
        if best is None or sse < best[1]:
            best = (d_ms, sse)
    c = np.array(curve)
    k = int(best[0])
    if 0 < k < 300:   # parabolic refinement
        a, b, cc = c[k - 1, 1], c[k, 1], c[k + 1, 1]
        off = 0.5 * (a - cc) / (a - 2 * b + cc)
    else:
        off = 0.0
    return (k + off) / 1000, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-confirm-motion", action="store_true")
    a = ap.parse_args()
    if not a.i_confirm_motion:
        sys.exit("refused: --i-confirm-motion")
    box = WorkspaceBox.from_yaml(os.path.join(ROOT, "config", "workspace.yaml"))
    zcfg = load_cfg(os.path.join(ROOT, "config", "zed.yaml"))
    cam = ZedCamera(zcfg).start()
    time.sleep(1.0)
    print(f"ZED {cam.fps_measured:.1f} fps")
    tag = time.strftime("%Y%m%d_%H%M%S")
    with KortexIO() as io:
        print("arm state:", io.clear_faults_if_any())
        try:
            r = move_checked(io, box, START, None, 8.0, True, print)   # free wrist yaw
        except MoveRefused as e:
            sys.exit(f"refused: {e}")
        if not r["ok"]:
            sys.exit("could not reach start")
        time.sleep(0.5)
        lg = FeedbackLogger().start()
        # 1) localisation
        rec = Recorder(cam).start()
        f_loc, T_loc = steps_profile("x", reps=1, ton=1.0, toff=0.5)
        run_twist(io, lg, box, f_loc, T_loc)
        rec.stop()
        cx, cy, energy = find_template(rec.frames[: len(rec.frames) // 2])
        print(f"template at ({cx}, {cy}) from {len(rec.frames)} localisation frames")
        h = TPL // 2 + SEARCH + 40
        crop = (max(0, cx - h), max(0, cy - h), cx + h, cy + h)
        # 2) recording
        rec = Recorder(cam, crop).start()
        time.sleep(0.3)
        for axis in ("x", "y"):
            f, T = steps_profile(axis)
            run_twist(io, lg, box, f, T)
            time.sleep(0.5)
        rec.stop()
        lg.stop()
    cam.stop()
    fb = np.array(lg.rows)
    frames, t_img = rec.frames, np.array(rec.ts)
    ccx, ccy = cx - crop[0], cy - crop[1]
    uv = track(frames, ccx, ccy)
    good = uv[:, 2] > 0.8
    print(f"tracked {len(frames)} frames, match score median {np.median(uv[:, 2]):.3f}, "
          f"{(~good).sum()} below 0.8; image motion range u {np.ptp(uv[:, 0]):.1f} px, v {np.ptp(uv[:, 1]):.1f} px")
    d, curve = estimate_delay(t_img[good], uv[good, :2], fb)
    # robustness: separately on x and y halves
    half = t_img[good] < t_img[good][0] + (t_img[good][-1] - t_img[good][0]) / 2
    dx_, _ = estimate_delay(t_img[good][half], uv[good][half, :2], fb)
    dy_, _ = estimate_delay(t_img[good][~half], uv[good][~half, :2], fb)
    # detector timing on full frames
    det = RedCubeDetector(zcfg)
    cam = ZedCamera(zcfg).start(); time.sleep(0.5)
    tt = []
    for _ in range(100):
        img = cam.frame()[0]
        s = time.perf_counter(); det.detect(img); tt.append(time.perf_counter() - s)
    fps = cam.fps_measured
    cam.stop()
    det_ms = float(np.median(tt) * 1000)
    print(f"CAMERA DELAY (motion -> frame in Python): {d*1000:.1f} ms  (x-half {dx_*1000:.1f}, y-half {dy_*1000:.1f}); "
          f"detector {det_ms:.1f} ms median; camera {fps:.1f} fps")
    os.makedirs(os.path.join(ROOT, "data", "ident", "plots"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "data", "ident", f"camdelay_{tag}.npz"), t_img=t_img, uv=uv, fb=fb,
                        curve=curve, crop=np.array(crop))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(curve[:, 0], curve[:, 1] / curve[:, 1].min(), color="#1565c0")
    ax[0].axvline(d * 1000, color="#d84315", ls="--", label=f"delay {d*1000:.0f} ms")
    ax[0].set_xlabel("assumed camera delay [ms]"); ax[0].set_ylabel("fit SSE (rel.)"); ax[0].legend(); ax[0].grid(alpha=.3)
    X = np.c_[np.interp(t_img[good] - d, fb[:, 0], fb[:, 1]), np.interp(t_img[good] - d, fb[:, 0], fb[:, 2]), np.ones(good.sum())]
    coef = np.linalg.lstsq(X, uv[good, 0], rcond=None)[0]
    X0 = np.c_[np.interp(t_img[good], fb[:, 0], fb[:, 1]), np.interp(t_img[good], fb[:, 0], fb[:, 2]), np.ones(good.sum())]
    tt0 = t_img[good] - t_img[0]
    ax[1].plot(tt0, uv[good, 0], ".", ms=2, color="#1565c0", label="image u (tracked)")
    ax[1].plot(tt0, X0 @ coef, color="#999", lw=1, label="encoders, no delay")
    ax[1].plot(tt0, X @ coef, color="#d84315", lw=1, label=f"encoders shifted {d*1000:.0f} ms")
    ax[1].set_xlim(0.5, 4.5); ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("u [px]"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout()
    png = os.path.join(ROOT, "data", "ident", "plots", f"camdelay_{tag}.png")
    fig.savefig(png, dpi=110)
    with open(os.path.join(ROOT, "config", "camera_delay.yaml"), "w") as f_:
        yaml.safe_dump({"motion_to_frame_s": round(float(d), 4), "x_half_s": round(float(dx_), 4), "y_half_s": round(float(dy_), 4),
                        "detector_ms_median": round(det_ms, 2), "camera_fps": round(float(fps), 1),
                        "total_vision_delay_s": round(float(d) + det_ms / 1000, 4),
                        "method": "template-tracked gripper in ZED vs 250 Hz encoders, LS over delay",
                        "source": f"camdelay_{tag}", "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, f_, sort_keys=False)
    print("saved config/camera_delay.yaml,", png)


if __name__ == "__main__":
    main()
