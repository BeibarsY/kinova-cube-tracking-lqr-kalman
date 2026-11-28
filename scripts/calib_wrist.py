#!/usr/bin/env python3
"""Calibrate the wrist camera against the tool axis, using a cube that stays still on the table.

Model (tool pointing down, fixed capture height): a cube at base (cx, cy) seen from the tool at
(tx, ty) with yaw psi (tool theta_z) appears at wrist pixel
        p = J @ R(-psi) @ ([cx, cy] - [tx, ty]) + p0
J (2x2: scale, camera rotation, mirroring) and p0 (pixel of the tool axis at cube height) are
the calibration; (cx, cy) is fitted too. Data: small translations (+-2 cm) and wrist rotations
(+-30/60 deg) above the cube, all at the same z.  Inverse (used later):
        cube = t + R(psi) @ inv(J) @ (p - p0)

Motion: move_checked (IK + FK path check + watchdog, peak joint speed <= 8 deg/s).
Usage:  calib_wrist.py --i-confirm-motion      (cube must already be under the gripper)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from move_to_pose import MoveRefused, move_checked  # noqa: E402
from robt615.kortex_io import KortexIO  # noqa: E402
from robt615.safety import WorkspaceBox  # noqa: E402
from robt615.vision import RedCubeDetector, ZedCamera, load_cfg  # noqa: E402

OUT = os.path.join(ROOT, "config", "wrist_calib.yaml")
IMG_DIR = os.path.join(ROOT, "data", "calib", "wrist")


def rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def measure(cam, det, io, n=12):
    """Median cube pixel over n fresh frames + mean tool pose."""
    time.sleep(0.6)  # settle + auto exposure
    us, vs, last, img = [], [], -1, None
    t0 = time.time()
    while len(us) < n and time.time() - t0 < 3:
        f, _, s = cam.frame()
        if s == last:
            time.sleep(0.005)
            continue
        last, img = s, f
        d = det.detect(f)
        if d:
            us.append(d.u); vs.append(d.v)
    fb = io.cyclic.RefreshFeedback()
    b = fb.base
    if len(us) < n // 2:
        return None, (b.tool_pose_x, b.tool_pose_y, b.tool_pose_theta_z), img
    return (float(np.median(us)), float(np.median(vs)), float(np.std(us)), float(np.std(vs))), \
        (b.tool_pose_x, b.tool_pose_y, b.tool_pose_theta_z), img


def fit(obs):
    """obs: list of (pixel(2), t(2), psi_deg). Returns J, p0, c, residuals(px)."""
    P = np.array([o[0] for o in obs]); T = np.array([o[1] for o in obs]); S = np.array([o[2] for o in obs])
    # init from the psi~0 translations: p = -J t + const
    m = np.abs(S - S[0]) < 5
    A = np.c_[-T[m], np.ones(m.sum())]
    sol = np.linalg.lstsq(A, P[m], rcond=None)[0]
    J0 = sol[:2].T
    c0 = T[0]
    x0 = np.r_[J0.ravel(), P[0], c0]

    def res(x):
        J, p0, c = x[:4].reshape(2, 2), x[4:6], x[6:8]
        pred = np.array([J @ rot(-s) @ (c - t) + p0 for t, s in zip(T, S)])
        return (pred - P).ravel()
    r = least_squares(res, x0)
    J, p0, c = r.x[:4].reshape(2, 2), r.x[4:6], r.x[6:8]
    return J, p0, c, r.fun.reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-confirm-motion", action="store_true")
    ap.add_argument("--step", type=float, default=0.02)
    a = ap.parse_args()
    if not a.i_confirm_motion:
        sys.exit("refused: --i-confirm-motion")
    box = WorkspaceBox.from_yaml(os.path.join(ROOT, "config", "workspace.yaml"))
    wcfg = load_cfg(os.path.join(ROOT, "config", "wrist_cam.yaml"))
    cam, det = ZedCamera(wcfg).start(), RedCubeDetector(wcfg)
    os.makedirs(IMG_DIR, exist_ok=True)
    obs = []
    with KortexIO() as io:
        print("arm state:", io.clear_faults_if_any())
        fb = io.cyclic.RefreshFeedback()
        t0 = (fb.base.tool_pose_x, fb.base.tool_pose_y, fb.base.tool_pose_z)
        print("centre tool:", [round(v, 4) for v in t0])
        s = a.step
        plan = [((0, 0), 0), ((0, 0), 30), ((0, 0), 60), ((0, 0), -30), ((0, 0), -60), ((0, 0), 0),
                ((s, 0), 0), ((-s, 0), 0), ((0, s), 0), ((0, -s), 0), ((s, s), 45), ((-s, -s), -45),
                ((0, 0), 0)]
        for k, ((dx, dy), psi) in enumerate(plan):
            target = (t0[0] + dx, t0[1] + dy, t0[2])
            try:
                r = move_checked(io, box, target, (180.0, 0.0, float(psi)), 8.0, True, lambda m: None)
            except MoveRefused as e:
                print(f"[{k}] {target} psi={psi}: refused ({e}), skipped")
                continue
            if not r["ok"]:
                print(f"[{k}] motion not completed: {r.get('reason') or r.get('event')} -> abort")
                break
            m, tp, img = measure(cam, det, io)
            cv2.imwrite(os.path.join(IMG_DIR, f"w{k:02d}_psi{psi:+d}.png"), img)
            if m is None:
                print(f"[{k}] tool {np.round(tp, 4)}: cube NOT visible in wrist cam, skipped")
                continue
            print(f"[{k}] tool ({tp[0]:.4f}, {tp[1]:.4f}) psi {tp[2]:+7.2f} -> cube px ({m[0]:.1f}, {m[1]:.1f}) "
                  f"std ({m[2]:.2f}, {m[3]:.2f})", flush=True)
            # tool theta_z for "pointing down": (180,0,psi) can also come back as (0,180,180-psi)
            obs.append(((m[0], m[1]), (tp[0], tp[1]), psi))
    cam.stop()
    if len(obs) < 6:
        sys.exit(f"only {len(obs)} observations - not enough")
    J, p0, c, res = fit(obs)
    rpx = np.linalg.norm(res, axis=1)
    mm_per_px = 1000.0 / np.sqrt(abs(np.linalg.det(J)))
    print(f"\nJ (px/m) =\n{np.round(J, 1)}\np0 (tool axis, px) = {np.round(p0, 1)}   "
          f"scale ~{mm_per_px:.3f} mm/px")
    print(f"cube fitted at base ({c[0]:.4f}, {c[1]:.4f})")
    print(f"residuals px: rms {np.sqrt(np.mean(rpx**2)):.2f}, max {rpx.max():.2f}  "
          f"(= {np.sqrt(np.mean(rpx**2))*mm_per_px:.2f} / {rpx.max()*mm_per_px:.2f} mm)")
    data = {"J_px_per_m": J.tolist(), "p0_px": p0.tolist(), "tool_z_m": round(float(t0[2]), 4),
            "model": "p = J R(-psi) (cube - tool) + p0 ; cube = tool + R(psi) inv(J) (p - p0); psi = commanded theta_z",
            "mm_per_px": round(float(mm_per_px), 4),
            "residual_rms_px": round(float(np.sqrt(np.mean(rpx ** 2))), 3),
            "residual_max_px": round(float(rpx.max()), 3), "n_obs": len(obs),
            "cube_fit_xy": [round(float(c[0]), 5), round(float(c[1]), 5)],
            "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(OUT, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
