#!/usr/bin/env python3
"""Stage 3 data: record red-cube detections while the operator moves the cube by hand.
NO robot motion (the robot is not even connected).

Window shows the live detection, the calibrated region (homography valid area) and a
scripted timeline of what to do. Enter starts the recording, Q quits.
Output: data/kalman/cube_<ts>.csv with t_frame (perf_counter when the frame reached Python),
u, v, area, x, y (base frame via config/homography.yaml), seen (0/1).
"""
from __future__ import annotations

import csv
import os
import sys
import time

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from robt615.vision import RedCubeDetector, ZedCamera, apply_h, load_cfg  # noqa: E402

DURATION = 60.0
TIMELINE = [(0, 8, "не трогайте кубик (шум измерения)"),
            (8, 20, "медленно по прямой туда-обратно"),
            (20, 32, "по кругу, плавно"),
            (32, 46, "быстрее, с резкими остановками и разворотами"),
            (46, 54, "свободно, как будете двигать при слежении"),
            (54, 60, "не трогайте кубик")]
VALID = [(0.25, -0.15), (0.43, -0.15), (0.43, 0.10), (0.25, 0.10)]   # calibrated region (base xy)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def main():
    zcfg = load_cfg(os.path.join(ROOT, "config", "zed.yaml"))
    H = np.array(load_cfg(os.path.join(ROOT, "config", "homography.yaml"))["H_pixel_to_base_xy"])
    Hinv = np.linalg.inv(H)
    valid_px = np.array([apply_h(Hinv, *p) for p in VALID], np.int32)
    det, cam = RedCubeDetector(zcfg), ZedCamera(zcfg).start()
    font, fontb = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 30)
    win = "record cube"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    rows, t_start, last_seq = [], None, -1
    out_dir = os.path.join(ROOT, "data", "kalman")
    os.makedirs(out_dir, exist_ok=True)
    while True:
        img, t_img, seq = cam.frame()
        if seq == last_seq:
            k = cv2.waitKeyEx(1)
        else:
            last_seq = seq
            d = det.detect(img)
            xy = apply_h(H, d.u, d.v) if d else (np.nan, np.nan)
            now = time.perf_counter()
            if t_start is not None:
                rows.append((t_img, d.u if d else np.nan, d.v if d else np.nan, d.area if d else 0,
                             xy[0], xy[1], int(d is not None)))
                if t_img - t_start > DURATION:
                    break
            vis = img.copy()
            cv2.polylines(vis, [valid_px], True, (0, 200, 0), 2)
            if d:
                cv2.drawMarker(vis, (int(d.u), int(d.v)), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
            im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(im)
            if t_start is None:
                title, col = "Enter — начать запись (60 с). Кубик держите внутри зелёной рамки", (46, 125, 50)
            else:
                el = t_img - t_start
                phase = next((p for a, b, p in TIMELINE if a <= el < b), "")
                title, col = f"ЗАПИСЬ {el:4.1f}/{DURATION:.0f} с:  {phase}", (176, 0, 32)
            dr.rectangle([0, 0, im.width, 48], fill=col)
            dr.text((12, 8), title, font=fontb, fill=(255, 255, 255))
            info = (f"кубик: x={xy[0]:+.3f} y={xy[1]:+.3f} м" if d else "кубик НЕ ВИДЕН") + \
                   f"   камера {cam.fps_measured:.0f} к/с   Q — выход"
            dr.text((12, 56), info, font=font, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
            cv2.imshow(win, cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
            k = cv2.waitKeyEx(1)
        if k != -1:
            k &= 0xFFFFF
            if k in (ord("q"), ord("Q"), 27, 1081, 1049):
                break
            if k in (13, 10, 141) and t_start is None:
                t_start = time.perf_counter()
                print("recording started", flush=True)
    cam.stop()
    cv2.destroyAllWindows()
    if rows:
        path = os.path.join(out_dir, f"cube_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_frame", "u", "v", "area", "x", "y", "seen"])
            w.writerows(rows)
        seen = np.mean([r[6] for r in rows])
        print(f"saved {path}: {len(rows)} frames, {len(rows)/(rows[-1][0]-rows[0][0]):.1f} fps, seen {seen*100:.1f}%")


if __name__ == "__main__":
    main()
