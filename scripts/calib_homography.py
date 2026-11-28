#!/usr/bin/env python3
"""Stage 1: homography ZED left-image pixels -> table (x, y) in the robot BASE frame.

READ-ONLY: reads the tool pose over a UDP BaseCyclic session and frames from the ZED.
It never commands the robot; move the gripper with keyboard_jog.py in parallel.

Procedure (per point):
  1. put the red cube somewhere on the foam (same face towards the camera each time)
  2. jog the gripper (pointing down) so that it is centred right above the cube
  3. click this window, press C -> 0.6 s of frames + robot poses are averaged into one pair
Spread 6-9 points over the foam (corners + middle). With >= 4 pairs H is fitted and saved
after every capture; with >= 5 the leave-one-out error is shown.

Keys: C capture   U undo last   S save   Q/Esc quit   (Cyrillic layout works too)
The cube point used is the blob centroid - the same point the tracker will use.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from robt615.kortex_io import CyclicReader  # noqa: E402
from robt615.vision import (RedCubeDetector, ZedCamera, apply_h, homography_errors,  # noqa: E402
                            load_cfg)

PAIRS = os.path.join(ROOT, "data", "calib", "homography_pairs.csv")
OUT = os.path.join(ROOT, "config", "homography.yaml")
IMG_DIR = os.path.join(ROOT, "data", "calib", "captures")
REQUEST = os.path.join(ROOT, "data", "calib", "capture_request")
STATUS = os.path.join(ROOT, "data", "calib", "status.txt")


def set_status(msg):
    with open(STATUS, "w") as f:
        f.write(time.strftime("%H:%M:%S ") + msg)
# x, y = cube position in the base frame (= tool x, y, or tool + wrist-camera offset if source=wrist)
FIELDS = ["n", "time", "u", "v", "u_std", "v_std", "area", "x", "y", "z", "theta_x", "theta_y",
          "theta_z", "image",
          "tool_x", "tool_y", "wrist_u", "wrist_v", "source"]
CAPTURE_S = 0.6
MAX_PX_STD = 1.5
MAX_ROBOT_RANGE_M = 0.001
KEYS = {"c": {ord("c"), ord("C"), 1089, 1057}, "u": {ord("u"), ord("U"), 1075, 1043},
        "s": {ord("s"), ord("S"), 1099, 1067}, "q": {ord("q"), ord("Q"), 27, 1081, 1049}}


def load_pairs():
    if not os.path.exists(PAIRS):
        return []
    with open(PAIRS) as f:
        return list(csv.DictReader(f))


def write_pairs(rows):
    os.makedirs(os.path.dirname(PAIRS), exist_ok=True)
    with open(PAIRS, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)


def solve(rows, img_shape, zed_cfg):
    if len(rows) < 4:
        return None, None, None
    px = [(float(r["u"]), float(r["v"])) for r in rows]
    xy = [(float(r["x"]), float(r["y"])) for r in rows]
    H, fit, loo = homography_errors(px, xy)
    data = {
        "H_pixel_to_base_xy": [[float(x) for x in row] for row in H],
        "n_pairs": len(rows),
        "fit_rms_mm": round(float(np.sqrt(np.mean(fit ** 2)) * 1000), 2),
        "fit_max_mm": round(float(fit.max() * 1000), 2),
        "loo_rms_mm": None if loo is None else round(float(np.sqrt(np.mean(loo ** 2)) * 1000), 2),
        "loo_max_mm": None if loo is None else round(float(loo.max() * 1000), 2),
        "image_size_wh": [int(img_shape[1]), int(img_shape[0])],
        "camera": {"device": zed_cfg["device"], "width": zed_cfg["width"], "height": zed_cfg["height"],
                   "image": "left half"},
        "point": "red blob centroid (config/zed.yaml detector)",
        "tool_z_mean_m": round(float(np.mean([float(r["z"]) for r in rows])), 4),
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pairs_file": os.path.relpath(PAIRS, ROOT),
    }
    with open(OUT, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return H, fit, loo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="back up and clear existing pairs")
    a = ap.parse_args()
    zcfg = load_cfg(os.path.join(ROOT, "config", "zed.yaml"))
    if a.fresh and os.path.exists(PAIRS):
        bak = PAIRS.replace(".csv", time.strftime("_%Y%m%d_%H%M%S.bak.csv"))
        shutil.move(PAIRS, bak)
        print("old pairs moved to", bak)
    rows = load_pairs()
    os.makedirs(IMG_DIR, exist_ok=True)
    det = RedCubeDetector(zcfg)
    cam = ZedCamera(zcfg).start()
    H = fit = loo = None
    msg = f"{len(rows)} pairs loaded" if rows else "no pairs yet"
    if os.path.exists(REQUEST):
        os.remove(REQUEST)               # stale request from before start
    win = "calib homography [read-only]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1100, 620)
    cv2.moveWindow(win, 0, 770)   # below the (topmost, centred) jog window
    last_status = 0.0
    with CyclicReader() as rob:
        if len(rows) >= 4:
            H, fit, loo = solve(rows, cam.frame()[0].shape, zcfg)
        while True:
            img, t_img, seq = cam.frame()
            d = det.detect(img)
            p, th, jv = rob.tool()
            vis = img.copy()
            cv2.polylines(vis, [det.roi_poly], True, (255, 200, 0), 1)
            if d:
                x0, y0, w, h = d.bbox
                cv2.rectangle(vis, (x0, y0), (x0 + w, y0 + h), (0, 255, 0), 2)
                cv2.drawMarker(vis, (int(d.u), int(d.v)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            for r in rows:
                cv2.circle(vis, (int(float(r["u"])), int(float(r["v"]))), 6, (255, 0, 255), 2)
                cv2.putText(vis, r["n"], (int(float(r["u"])) + 8, int(float(r["v"])) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            lines = [f"tool x={p[0]:+.4f} y={p[1]:+.4f} z={p[2]:+.4f}  th=({th[0]:.0f},{th[1]:.0f},{th[2]:.0f})"
                     f"  |qdot|max={jv:.1f}  cam {cam.fps_measured:.0f} fps",
                     f"cube: {'(%.1f, %.1f) area %d' % (d.u, d.v, d.area) if d else 'NOT FOUND'}"
                     f"   pairs: {len(rows)}"]
            if H is not None:
                gu = np.linalg.inv(H) @ np.array([p[0], p[1], 1.0])
                cv2.drawMarker(vis, (int(gu[0] / gu[2]), int(gu[1] / gu[2])), (0, 0, 255),
                               cv2.MARKER_TILTED_CROSS, 24, 2)
                cube_xy = apply_h(H, d.u, d.v) if d else None
                lines.append(f"H: fit rms {np.sqrt(np.mean(fit**2))*1000:.1f} mm"
                             + (f", leave-one-out rms {np.sqrt(np.mean(loo**2))*1000:.1f} max {loo.max()*1000:.1f} mm"
                                if loo is not None else "")
                             + (f"   cube->base ({cube_xy[0]:+.4f}, {cube_xy[1]:+.4f}), "
                                f"gripper-cube {np.hypot(cube_xy[0]-p[0], cube_xy[1]-p[1])*1000:.0f} mm"
                                if cube_xy else ""))
            lines.append(msg)
            lines.append("C capture  U undo  S save  Q quit   (red X = gripper projected by H)")
            for i, t in enumerate(lines):
                cv2.putText(vis, t, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(vis, t, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(win, vis)
            if time.perf_counter() - last_status > 0.3:
                last_status = time.perf_counter()
                set_status(f"{len(rows)} pairs | cube {'seen' if d else 'NOT FOUND'} | last: {msg}")
            k = cv2.waitKeyEx(15)
            if os.path.exists(REQUEST):      # C pressed in the jog window
                try:
                    os.remove(REQUEST)
                except OSError:
                    pass
                k = ord("c")
            if k == -1:
                continue
            k &= 0xFFFFF
            if k in KEYS["q"]:
                break
            if k in KEYS["u"] and rows:
                rows.pop()
                write_pairs(rows)
                H, fit, loo = solve(rows, img.shape, zcfg) if len(rows) >= 4 else (None, None, None)
                msg = f"removed last pair, {len(rows)} left"
            elif k in KEYS["s"]:
                H, fit, loo = solve(rows, img.shape, zcfg)
                msg = f"saved {OUT}" if H is not None else "need >= 4 pairs"
            elif k in KEYS["c"]:
                us, vs, areas, ps, ths, last_seq = [], [], [], [], [], -1
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < CAPTURE_S:
                    f, _, s = cam.frame()
                    if s != last_seq:
                        last_seq = s
                        dd = det.detect(f)
                        if dd:
                            us.append(dd.u); vs.append(dd.v); areas.append(dd.area)
                        pp, tt, _ = rob.tool()
                        ps.append(pp); ths.append(tt)
                    time.sleep(0.005)
                ps = np.array(ps)
                rng = (ps.max(0) - ps.min(0))[:2].max() if len(ps) else 1.0
                if len(us) < 8:
                    msg = f"REJECTED: cube seen in only {len(us)} frames"
                elif max(np.std(us), np.std(vs)) > MAX_PX_STD:
                    msg = f"REJECTED: cube centroid jitters {max(np.std(us), np.std(vs)):.1f} px"
                elif rng > MAX_ROBOT_RANGE_M:
                    msg = f"REJECTED: robot moving ({rng*1000:.1f} mm during capture)"
                else:
                    n = len(rows) + 1
                    name = os.path.join(IMG_DIR, f"pair_{n:02d}_{time.strftime('%H%M%S')}.png")
                    cv2.imwrite(name, f)
                    pm, tm = ps.mean(0), np.array(ths).mean(0)
                    rows.append({"n": str(n), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "u": f"{np.mean(us):.2f}", "v": f"{np.mean(vs):.2f}",
                                 "u_std": f"{np.std(us):.2f}", "v_std": f"{np.std(vs):.2f}",
                                 "area": str(int(np.mean(areas))),
                                 "x": f"{pm[0]:.5f}", "y": f"{pm[1]:.5f}", "z": f"{pm[2]:.5f}",
                                 "theta_x": f"{tm[0]:.2f}", "theta_y": f"{tm[1]:.2f}",
                                 "theta_z": f"{tm[2]:.2f}", "image": os.path.relpath(name, ROOT)})
                    write_pairs(rows)
                    msg = (f"pair {n}: px ({np.mean(us):.1f}, {np.mean(vs):.1f}) -> "
                           f"base ({pm[0]:+.4f}, {pm[1]:+.4f})")
                    if len(rows) >= 4:
                        H, fit, loo = solve(rows, img.shape, zcfg)
                        msg += f"; H saved, fit rms {np.sqrt(np.mean(fit**2))*1000:.1f} mm"
                print(msg, flush=True)
    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
