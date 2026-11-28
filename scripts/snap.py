#!/usr/bin/env python3
"""Save one ZED left frame (read-only): snap.py out.png [--mark-cube]"""
import os, sys, time
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from robt615.vision import ZedCamera, RedCubeDetector, load_cfg
cfg = load_cfg(os.path.join(ROOT, "config", "zed.yaml"))
cam = ZedCamera(cfg).start()
time.sleep(1.0)  # auto exposure
img = cam.frame()[0]
cam.stop()
d = RedCubeDetector(cfg).detect(img)
cv2.polylines(img, [RedCubeDetector(cfg).roi_poly], True, (255, 200, 0), 1)
cv2.imwrite(sys.argv[1], img)
print("cube:", None if d is None else (round(d.u), round(d.v), d.area))
