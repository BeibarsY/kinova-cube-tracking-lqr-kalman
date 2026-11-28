"""Cube test trajectories (base frame), centred in the calibrated region."""
from __future__ import annotations

import numpy as np

CENTRE = np.array([0.34, -0.02])


def line(speed, amp=0.05, t_start=1.0, axis=(1.0, 0.0)):
    """Back and forth along `axis`, constant speed, +-amp, starts at the centre."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    period = 4 * amp / speed

    def f(t):
        s = max(0.0, t - t_start)
        ph = (s / period) % 1.0
        tri = 4 * ph if ph < 0.25 else (2 - 4 * ph if ph < 0.75 else 4 * ph - 4)
        return CENTRE + a * amp * tri
    return f


def circle(speed, radius=0.04, t_start=1.0):
    """Circle through the centre point (starts there), constant speed."""
    w = speed / radius

    def f(t):
        s = max(0.0, t - t_start)
        return CENTRE + radius * np.array([np.cos(w * s) - 1.0, np.sin(w * s)])
    return f


def step(jump=0.08, t_jump=1.0, direction=(1.0, -1.0)):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    start = CENTRE - d * jump / 2

    def f(t):
        return start + (d * jump if t >= t_jump else 0.0)
    return f


def replay(csv_path, t_from=8.0, t_to=54.0, time_scale=1.0, t_start=1.0):
    """Recorded hand trajectory (stage 3), optionally slowed down (time_scale > 1)."""
    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    t = d["t_frame"] - d["t_frame"][0]
    m = (d["seen"] > 0) & (t >= t_from) & (t <= t_to)
    tt, x, y = (t[m] - t_from) * time_scale, d["x"][m], d["y"][m]

    def f(ts):
        s = max(0.0, ts - t_start)
        return np.array([np.interp(s, tt, x), np.interp(s, tt, y)])
    return f, tt[-1] + t_start
