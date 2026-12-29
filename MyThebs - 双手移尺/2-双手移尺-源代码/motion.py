"""Plan paired wrist paths on the unmodified joint transforms of AzureLoong.xml.

The endpoints are *virtual gauges*, not force sensors or a grasp constraint.
Joint order is derived by name: the right arm, then the left arm.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "official" / "models"
NAMES = [f"J_arm_{s}_0{i}" for s in "rl" for i in range(1, 8)]
MODEL = ET.parse(MODELS / "AzureLoong.xml")
CFG = json.loads((MODELS.parent / "common/joint_ctrl_config.json").read_text())
KP, KD, LIM, FC = [
    np.array([CFG[n][k] for n in NAMES], float) for k in ("kp", "kd", "maxTorque", "PVT_LPF_Fc")
]


def v(s):
    return np.fromstring(s, sep=" ")


def attr(el, field):
    return np.array([v(MODEL.find(f".//{el}[@name='{n}']").get(field)) for n in NAMES])


OFF = np.array([v(MODEL.find(f".//body[@name='Link_{n[2:]}']").get("pos")) for n in NAMES])
AX = attr("joint", "axis")
RANGE = attr("joint", "range")
TIP = np.array([[0.0, -0.146, -0.028], [0.0, 0.146, -0.028]])
Q0 = np.array(
    [[0.2, -1.24, -1.7, 1.55, 0.0, 0.0, 0.0], [-0.2, -1.24, 1.7, 1.55, 0.0, 0.0, 0.0]]
)
DT = 0.001
# x is forward, positive y is the robot's left. All dimensions are in metres.
WIDTH = 0.440
DUR = 4.2


def fk(q, side, detail=False):
    """Terminal marker in the torso frame. Accepts an (N,7) batch."""
    q = np.atleast_2d(q)
    r = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    p = np.zeros((len(q), 3))
    s = slice(side * 7, side * 7 + 7)
    ax = AX[s]
    rot = (
        Rotation.from_rotvec((q[:, :, None] * ax).reshape(-1, 3))
        .as_matrix()
        .reshape(-1, 7, 3, 3)
    )
    pos = []
    axes = []
    for k, a in enumerate(OFF[s]):
        p = p + r @ a
        if detail:
            pos.append(p)
            axes.append(r @ ax[k])
        r = r @ rot[:, k]
    tip = p + r @ TIP[side]
    if not detail:
        return tip
    axes = np.stack(axes, 1)
    vel = np.cross(axes, tip[:, None] - np.stack(pos, 1))
    return tip, r, np.concatenate([vel, axes], axis=2).transpose(0, 2, 1)


def points(q):
    return np.stack([fk(q[:, 7 * k : 7 * k + 7], k) for k in range(2)], axis=1)


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


def target(t):
    # Rests at both ends and at the left landing. No instantaneous direction change.
    u = smooth((t - 0.44) / 1.42) - smooth((t - 2.30) / 1.42)
    arch = np.sin(np.pi * u)
    ctr = np.stack([0.490 + 0.024 * arch, -0.086 + 0.172 * u, 0.112 + 0.116 * arch], axis=1)
    return ctr[:, None] + np.array([[0.0, -WIDTH / 2, 0.0], [0.0, WIDTH / 2, 0.0]])


def solve(t):
    # Damped least squares, including the orientation of each virtual gauge end.
    xs = target(t)
    angles = []
    for k in range(2):
        q = np.tile(Q0[k], (len(t), 1))
        goal = fk(Q0[k], k, True)[1][0]
        for _ in range(22):
            tip, r, J = fk(q, k, True)
            e = np.concatenate(
                [
                    xs[:, k] - tip,
                    0.19 * Rotation.from_matrix(goal @ r.transpose(0, 2, 1)).as_rotvec(),
                ],
                axis=1,
            )
            if abs(e).max() < 1e-9:
                break
            J[:, 3:] *= 0.19
            rhs = np.linalg.solve(J @ J.transpose(0, 2, 1) + 1e-7 * np.eye(6), e[..., None])
            step = (J.transpose(0, 2, 1) @ rhs)[:, :, 0]
            q += np.clip(step, -0.15, 0.15)
        tip, r, _ = fk(q, k, True)
        pos_err = np.linalg.norm(xs[:, k] - tip, axis=1).max()
        rot_err = Rotation.from_matrix(goal @ r.transpose(0, 2, 1)).magnitude().max()
        if pos_err > 1e-6 or rot_err > 1e-6:
            raise ArithmeticError(f"IK residual {pos_err} m, {rot_err} rad")
        angles.append(q)
    return np.column_stack(angles)


def reference():
    t = np.arange(round(DUR / DT) + 1) * DT
    key = t[::10]
    sp = CubicSpline(key, solve(key), bc_type="clamped")
    q = sp(t)
    if not ((q > RANGE[:, 0] + 0.04) & (q < RANGE[:, 1] - 0.04)).all():
        raise ValueError("joint margin violated")
    return t, q, sp(t, 1), target(t)


if __name__ == "__main__":
    t, q, w, x = reference()
    print(
        "key samples",
        len(t),
        "maximum marker error (um)",
        np.linalg.norm(points(q) - x, axis=2).max() * 1e6,
    )
    print("joint range", np.round(q.min(0), 2), np.round(q.max(0), 2))
    print("max velocity", np.max(abs(w)).round(3))
