"""Software workspace box + speed limit for Cartesian velocity commands."""
from __future__ import annotations

import math
from dataclasses import dataclass

import yaml


@dataclass
class WorkspaceBox:
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    max_speed: float

    @classmethod
    def from_yaml(cls, path: str) -> "WorkspaceBox":
        with open(path) as f:
            c = yaml.safe_load(f)
        lo = tuple(float(c[k][0]) for k in "xyz")
        hi = tuple(float(c[k][1]) for k in "xyz")
        if any(l >= h for l, h in zip(lo, hi)):
            raise ValueError(f"bad box {lo} {hi}")
        return cls(lo, hi, float(c["max_speed"]))

    def contains(self, p) -> bool:
        return all(l <= x <= h for x, l, h in zip(p, self.lo, self.hi))

    def filter_velocity(self, p, v, lookahead_s: float):
        """Per axis: drop a velocity component that would take the predicted position
        p + v*lookahead past a face of the box. Components pointing back into the box are
        always allowed, so the arm can enter the box from outside but never leave it.
        Then cap |v| at max_speed. Returns (v_filtered, blocked_axes)."""
        out, blocked = [], []
        for i, (x, vi, l, h) in enumerate(zip(p, v, self.lo, self.hi)):
            nxt = x + vi * lookahead_s
            if (vi > 0 and nxt > h) or (vi < 0 and nxt < l):
                out.append(0.0)
                blocked.append("xyz"[i])
            else:
                out.append(float(vi))
        n = math.sqrt(sum(c * c for c in out))
        if n > self.max_speed:
            out = [c * self.max_speed / n for c in out]
        return out, blocked
