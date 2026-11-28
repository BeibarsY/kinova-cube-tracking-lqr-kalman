#!/usr/bin/env python3
"""Small final media package for the presentation / report -> data/media/final/

videos/demo_3methods.mp4      the 3 real-cube demo runs side by side (top: ZED, bottom: wrist camera)
videos/demo_<method>_*.mp4    per-method copies (zed_clean, wrist; window = with overlays, LQR+KF only)
shots/*.jpg                   a few frames (ZED + wrist), plus *_crop versions (table only, no faces)
fig*.png, table_stage5.md     from stage5_report_figs.py (+ model identification figure)
README.md                     what is what, with the key numbers
"""
from __future__ import annotations

import glob
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "media", "final")
DEMOS = [("P", "P (raw data)", "demo_p_raw"), ("LQR_raw", "LQR (raw data)", "demo_lqr_raw"),
         ("LQR_KF", "LQR + Kalman", "demo_lqr_kf")]
CROP = (230, 200, 1050, 720)        # x0, y0, x1, y1 of the ZED image: table area, no people


def demo_dir(tag):
    return sorted(glob.glob(os.path.join(ROOT, "data", "runs", f"*{tag}_slow_circle")))[-1]


def glitch_score(img):
    """USB transfer glitches show up as rows of saturated green/blue blocks -> large row-to-row jumps."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.percentile(np.abs(np.diff(g, axis=0)).mean(axis=1), 99.5))


def read_all(path):
    c = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    frames = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        frames.append(f)
    return frames


def label(img, text, scale=0.9):
    cv2.rectangle(img, (0, 0), (img.shape[1], 38), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "shots"), exist_ok=True)
    zed, wrist = {}, {}
    for key, name, tag in DEMOS:
        d = demo_dir(tag)
        zed[key], wrist[key] = read_all(os.path.join(d, "zed_clean.mp4")), read_all(os.path.join(d, "wrist.mp4"))
        shutil.copy(os.path.join(d, "zed_clean.mp4"), os.path.join(OUT, "videos", f"demo_{key}_zed.mp4"))
        shutil.copy(os.path.join(d, "wrist.mp4"), os.path.join(OUT, "videos", f"demo_{key}_wrist.mp4"))
        if key == "LQR_KF":
            shutil.copy(os.path.join(d, "window.mp4"), os.path.join(OUT, "videos", "demo_LQR_KF_window_overlay.mp4"))
    # side-by-side video: 3 columns x (ZED crop on top, wrist below)
    n = min(min(len(zed[k]), len(wrist[k])) for k, _, _ in DEMOS)
    col_w = 560
    x0, y0, x1, y1 = CROP
    zh = int((y1 - y0) * col_w / (x1 - x0))
    wh = int(480 * col_w / 640)
    vw = cv2.VideoWriter(os.path.join(OUT, "videos", "demo_3methods.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15.0,
                         (3 * col_w, 38 + zh + wh))
    for i in range(n):
        cols = []
        for key, name, _ in DEMOS:
            z = cv2.resize(zed[key][i][y0:y1, x0:x1], (col_w, zh))
            w = cv2.resize(wrist[key][i], (col_w, wh))
            head = label(np.zeros((38, col_w, 3), np.uint8), name)
            cols.append(np.vstack([head, z, w]))
        frame = np.hstack(cols)
        cv2.putText(frame, f"t = {i / 15:4.1f} s   top: side camera (ZED)   bottom: wrist camera", (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    # screenshots: for each demo the cleanest frame around 8 s and 20 s
    for key, name, tag in DEMOS:
        for t_target in (8.0, 20.0):
            cand = range(max(0, int((t_target - 1.5) * 15)), min(n, int((t_target + 1.5) * 15)))
            i = min(cand, key=lambda k: glitch_score(zed[key][k]))
            z, w = zed[key][i], wrist[key][i]
            w_r = cv2.resize(w, (int(w.shape[1] * z.shape[0] / w.shape[0]), z.shape[0]))
            both = np.hstack([z, w_r])
            base = os.path.join(OUT, "shots", f"demo_{key}_{t_target:02.0f}s")
            cv2.imwrite(base + ".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 92])
            zc = z[y0:y1, x0:x1]
            w_c = cv2.resize(w, (int(w.shape[1] * zc.shape[0] / w.shape[0]), zc.shape[0]))
            cv2.imwrite(base + "_crop.jpg", np.hstack([zc, w_c]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    # overlay snapshot (LQR+KF window, 8 s) and its crop
    d = demo_dir("demo_lqr_kf")
    snap = cv2.imread(os.path.join(d, "snap_08.0s.jpg"))
    if snap is not None:
        cv2.imwrite(os.path.join(OUT, "shots", "window_overlay_LQR_KF.jpg"), snap, [cv2.IMWRITE_JPEG_QUALITY, 92])
    # model identification figure
    chirp = sorted(glob.glob(os.path.join(ROOT, "data", "ident", "plots", "chirp_*_fit.png")))
    if chirp:
        shutil.copy(chirp[-1], os.path.join(OUT, "fig0_model_identification.png"))
    print("package ->", OUT)
    for root, _, files in os.walk(OUT):
        for f in sorted(files):
            p = os.path.join(root, f)
            print(f"  {os.path.relpath(p, OUT):45s} {os.path.getsize(p) / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
