"""ZED (UVC) capture thread + red cube detection + homography helpers."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import yaml


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class ZedCamera:
    """Owns a V4L2 device in a thread; frame() returns (image, t_capture_perf_counter, seq).
    ZED: side-by-side frame -> left half. Other cameras: cfg side_by_side: false."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cap = None
        self._lock = threading.Lock()
        self._latest = None
        self._run = False
        self._seq = 0
        self.fps_measured = 0.0

    def start(self):
        c = self.cfg
        self._cap = cv2.VideoCapture(c["device"], cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open {c['device']}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
        self._cap.set(cv2.CAP_PROP_FPS, c.get("fps", 30))
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()
        t0 = time.time()
        while self._latest is None and time.time() - t0 < 5:
            time.sleep(0.02)
        if self._latest is None:
            raise RuntimeError("ZED: no frames")
        return self

    def _loop(self):
        n, t_fps = 0, time.perf_counter()
        while self._run:
            ok, f = self._cap.read()
            t = time.perf_counter()
            if not ok:
                time.sleep(0.005)
                continue
            # V4L2 buffer timestamp (CLOCK_MONOTONIC = perf_counter's clock on Linux): immune to the
            # reader thread being late (GIL), which bunched read() times 8-35 ms apart (2026-11-26)
            t_buf = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not (0 < t - t_buf < 0.5):
                t_buf = t - 0.0163
            if self.cfg.get("side_by_side", True):
                f = f[:, : f.shape[1] // 2]
            with self._lock:
                self._seq += 1
                self._latest = (f, t, self._seq)
                self._latest_buf = t_buf
            n += 1
            if t - t_fps >= 1.0:
                self.fps_measured, n, t_fps = n / (t - t_fps), 0, t

    def frame(self):
        with self._lock:
            return self._latest

    def frame_ts(self):
        """(image, t_read, seq, t_buffer) - t_buffer: V4L2 capture timestamp in perf_counter time."""
        with self._lock:
            f, t, s = self._latest
            return f, t, s, self._latest_buf

    def stop(self):
        self._run = False
        time.sleep(0.1)
        if self._cap is not None:
            self._cap.release()


@dataclass
class Detection:
    u: float
    v: float
    area: int
    bbox: tuple[int, int, int, int]


class RedCubeDetector:
    def __init__(self, cfg: dict, shape=None):
        self.cfg = cfg
        self.roi_poly = np.array(cfg["roi"], np.int32) if cfg.get("roi") else None
        self._roi_mask = None
        self._k = np.ones((3, 3), np.uint8)

    def mask(self, img):
        c = self.cfg
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        m = np.zeros(h.shape, bool)
        for lo, hi in c["red_hue"]:
            m |= (h >= lo) & (h <= hi)
        m &= (s >= c["s_min"]) & (v >= c["v_min"])
        m = m.astype(np.uint8) * 255
        if self.roi_poly is not None:
            if self._roi_mask is None or self._roi_mask.shape != m.shape:
                self._roi_mask = np.zeros_like(m)
                cv2.fillPoly(self._roi_mask, [self.roi_poly], 255)
            m &= self._roi_mask
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._k)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._k)

    def detect(self, img, near=None, near_px=40.0, valid=None) -> Detection | None:
        """Largest red blob in the area range; with near=(u, v), the candidate closest to it
        (within near_px) wins - keeps the tracker on the cube when a hand/other red blob appears.
        valid(u, v) -> bool: candidates for which it is False are dropped first (e.g. outside the
        calibrated table region: a skin-coloured hand at the foam edge, 2026-11-28)."""
        m = self.mask(img)
        n, _, st, cents = cv2.connectedComponentsWithStats(m)
        cand = [k for k in range(1, n)
                if self.cfg["min_area_px"] <= st[k, cv2.CC_STAT_AREA] <= self.cfg["max_area_px"]
                and (valid is None or valid(cents[k][0], cents[k][1]))]
        if not cand:
            return None
        i = max(cand, key=lambda k: st[k, cv2.CC_STAT_AREA])
        if near is not None and len(cand) > 1:
            dist = {k: float(np.hypot(cents[k][0] - near[0], cents[k][1] - near[1])) for k in cand}
            kn = min(cand, key=dist.get)
            if dist[kn] <= near_px:
                i = kn
        a = int(st[i, cv2.CC_STAT_AREA])
        return Detection(float(cents[i][0]), float(cents[i][1]), a, tuple(int(x) for x in st[i, :4]))


def apply_h(H, u, v):
    p = H @ np.array([u, v, 1.0])
    return p[0] / p[2], p[1] / p[2]


def fit_homography(px, xy):
    """px: Nx2 pixels, xy: Nx2 metres. Plain least squares (DLT) on all points."""
    H, _ = cv2.findHomography(np.asarray(px, np.float64), np.asarray(xy, np.float64), 0)
    return H


def homography_errors(px, xy):
    """Returns (fit residuals [m], leave-one-out errors [m] or None if N < 5)."""
    px, xy = np.asarray(px, float), np.asarray(xy, float)
    H = fit_homography(px, xy)
    fit = np.array([np.hypot(*(np.array(apply_h(H, *p)) - q)) for p, q in zip(px, xy)])
    loo = None
    if len(px) >= 5:
        loo = []
        for i in range(len(px)):
            keep = np.arange(len(px)) != i
            Hi = fit_homography(px[keep], xy[keep])
            loo.append(np.hypot(*(np.array(apply_h(Hi, *px[i])) - xy[i])))
        loo = np.array(loo)
    return H, fit, loo
