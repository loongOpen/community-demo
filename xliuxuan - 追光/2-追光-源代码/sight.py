"""Projection, timestamp gating and a small causal predictive controller.

All internal angles are in radians. Time stamps are integer milliseconds.
The optical axis is +X in the pitch frame, left is +Y and up is +Z.
"""

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import numpy as np

FOCAL = 390.0
CENTRE = np.array([319.5, 179.5])
SIZE = (640, 360)
MAX_DELAY = 230
LIMIT_AGE = 200
HISTORY = 470
CAP = np.radians([19, 13])
MODES = ("hold", "linear", "learned", "guarded")


def rotation(angles):
    y, p = angles
    cy, sy, cp, sp = cos(y), sin(y), cos(p), sin(p)
    # Rz(yaw) @ Ry(-pitch). The physical pitch axis is negative Y.
    return np.array([[cy * cp, -sy, -cy * sp],
                     [sy * cp,  cy, -sy * sp],
                     [sp,       0.,       cp]])


def project(pose, target):
    """Distant beacon bearing. Translation and lens distortion are neglected."""
    x, y, z = rotation(pose).T @ rotation(target)[:, 0]
    if x <= 0:
        return None
    return CENTRE - FOCAL * np.array([y, z]) / x


def unproject(pose, pixel):
    left, up = (CENTRE - pixel) / FOCAL
    x, y, z = rotation(pose) @ np.array([1., left, up])
    return np.array([atan2(y, x), atan2(z, hypot(x, y))])


def errors(target, pose):
    """Great circle distance between the optical axis and the beacon."""
    y, p = target.T
    a, b = pose.T
    dot = np.cos(y - a) * np.cos(p) * np.cos(b) + np.sin(p) * np.sin(b)
    return np.degrees(np.arccos(np.clip(dot, -1., 1.)))


@dataclass(frozen=True)
class Frame:
    taken: int
    pixel: np.ndarray
    pose: np.ndarray


def features(times, values):
    """Summarise irregular samples at 3 scales. Per-axis rows share weights."""
    # Subtract the newest bearing to preserve invariance under constant offsets.
    t = (times - times[-1]) * .001
    z = values - values[-1]
    basis = []
    for width in (.130, .255, .470):
        keep = t >= -width
        x, y = t[keep], z[keep]
        if len(x) < 2:
            basis.extend((np.zeros(2), np.zeros(2)))
            continue
        dx = x - x.mean()
        v = (dx @ y) / (dx @ dx)
        # Slopes are scaled to displacements. The intercept captures curvature.
        basis.extend((v * .160, y.mean(axis=0) - v * x.mean()))
    return np.column_stack(basis)


def design(basis, age):
    a = min(age, LIMIT_AGE) / 160.
    return np.hstack((basis, basis * a, basis * a**2))


class Tracker:
    """No access to simulated target states, future frames or the simulator."""

    def __init__(self, mode, lead_ms=0, weights=None):
        if mode not in MODES or (mode in ("learned", "guarded") and weights is None):
            raise ValueError("Unknown or untrained controller")
        self.mode, self.lead, self.weights = mode, lead_ms, weights
        self.past = deque()
        self.rejected = self.restarts = 0
        self.basis = np.zeros((2, 6))
        self.anchor = np.zeros(2)
        self.breaks = np.full(2, -1000)
        self.ends = {}
        self.bounds = []

    def receive(self, frame, now):
        stamp = frame.taken
        bad_time = (stamp < 0 or not 0 <= now - stamp <= MAX_DELAY
                    or (self.past and stamp <= self.past[-1][0]))
        if (bad_time or np.shape(frame.pixel) != (2,) or np.shape(frame.pose) != (2,)
                or not np.isfinite(frame.pose).all() or not np.isfinite(frame.pixel).all()
                or np.any(np.asarray(frame.pixel) < 0) or np.any(np.asarray(frame.pixel) >= SIZE)):
            self.rejected += 1
            return False
        if self.past and stamp - self.past[-1][0] > MAX_DELAY:
            self.past.clear()
            self.breaks.fill(-1000)
            self.ends.clear()
            self.restarts += 1
        self.anchor = unproject(frame.pose, frame.pixel)
        self.past.append((stamp, self.anchor))
        while stamp - self.past[0][0] > HISTORY:
            self.past.popleft()
        ts, data = zip(*self.past)
        ts, data = np.asarray(ts), np.asarray(data)
        self.basis = features(ts, data)
        self.rest, self.flip, self.bounds = None, None, []
        if self.mode == "guarded":
            # Suppress extrapolation of centroid noise on a parked beacon.
            if ts[-1] - ts[0] >= 240 and np.ptp(data, axis=0).max() < np.radians(1.7):
                self.rest = np.median(data[-5:], axis=0)
            if len(ts) >= 4:
                recent = (data[-1] - data[-2]) * (1000 / (ts[-1] - ts[-2]))
                prior = (data[-2] - data[-4]) * (1000 / (ts[-2] - ts[-4]))
                flip = (prior * recent < 0) & (np.abs(prior - recent) > np.radians(65))
                if np.any(flip):
                    # Remove stale trend on just the reversing axis. Keep a
                    # brief memory so the next frame doesn't restore it.
                    for k in np.flatnonzero(flip):
                        self.breaks[k] = ts[-2]
                        sign = int(np.sign(prior[k]))
                        self.ends[k, sign] = stamp, sign * data[-2, k]
                dt = ts[-1] - self.breaks
                # Remember a recently observed turn, e.g. the end of a rail.
                # Forget it if the object moves past it or stops repeating.
                for (k, sign), (when, edge) in list(self.ends.items()):
                    headroom = edge + np.radians(1.) - sign * self.anchor[k]
                    if stamp - when > 2900 or headroom < -np.radians(1.):
                        del self.ends[k, sign]
                    else:
                        self.bounds.append((k, sign, max(0., headroom)))
                active = dt < 190
                if np.any(active):
                    v = np.zeros(2)
                    for k in np.flatnonzero(active):
                        i = int(np.searchsorted(ts, self.breaks[k]))
                        v[k] = (data[-1, k] - data[i, k]) * (1000 / dt[k])
                    self.flip = active, v
        return True

    def age(self, now):
        return now - self.past[-1][0] if self.past else -1

    def command(self, now):
        if not self.past or self.mode == "hold":
            return self.anchor
        if self.age(now) < 0:
            raise ValueError("Time must not run backwards")
        age = min(self.age(now), LIMIT_AGE)
        if self.rest is not None:
            return self.rest
        if self.mode == "linear":
            # Same servo lead, age freeze, output bound and timestamp gate.
            # Fall back to the wider window when two frames are far apart.
            i = 0 if len(self.past) < 2 or self.past[-1][0] - self.past[-2][0] <= 130 else 2
            corr = self.basis[:, i] * ((age + self.lead) / 160.)
        else:
            corr = design(self.basis, age) @ self.weights
        if self.flip is not None:
            mask, v = self.flip
            corr[mask] = v[mask] * (age + self.lead) * .001
        for k, sign, room in self.bounds:
            if sign * corr[k] > room:
                corr[k] = sign * room
        return self.anchor + np.clip(corr, -CAP, CAP)
