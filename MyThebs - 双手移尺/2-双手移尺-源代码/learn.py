"""Train a per-cycle torque feedforward table using MuJoCo rollouts only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from motion import DT, FC, KD, KP, LIM, RANGE, WIDTH, points, reference
from plant import Mj

ALPHA = DT / (DT + 1 / (2 * 3.1415 * FC))


def rollout(sim, ref, ff):
    t, qd, vd, target = ref
    q = np.empty_like(qd)
    v = np.empty_like(qd)
    tau = np.empty_like(qd)
    q[0], v[0] = sim.reset(qd[0])
    z = np.zeros(14)
    saturated = 0
    for i in range(len(t) - 1):
        # Link-side PVT controller; unit-gear actuators. The table is added after filtering.
        z += ALPHA * (KP * (qd[i] - q[i]) + KD * (vd[i] - v[i]) - z)
        u = z + ff[i]
        saturated += int((np.abs(u) > LIM).any())
        tau[i] = np.clip(u, -LIM, LIM)
        q[i + 1], v[i + 1] = sim.step(tau[i])
    tau[-1] = tau[-2]
    pair = points(q)
    center = (pair - target).mean(axis=1)
    vec = pair[:, 1, :] - pair[:, 0, :]

    def metric(x):
        return np.linalg.norm(x, axis=-1)

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    center_mm = metric(center) * 1000
    width_mm = 1000 * (metric(vec) - WIDTH)
    height_mm = 1000 * vec[:, 2]
    xyz_mm = metric(pair - target) * 1000
    fail = np.any((q < RANGE[:, 0]) | (q > RANGE[:, 1]))
    if not np.isfinite(q).all() or fail:
        raise ValueError("Invalid rollout")
    report = dict(
        center_rms_mm=rms(center_mm),
        tip_rms_mm=rms(xyz_mm),
        gap_rms_mm=rms(width_mm),
        gap_max_mm=float(np.abs(width_mm).max()),
        z_rms_mm=rms(height_mm),
        z_max_mm=float(np.abs(height_mm).max()),
        tip_max_mm=float(xyz_mm.max()),
        peak_torque_nm=float(abs(tau).max()),
        peak_fraction=float((abs(tau) / LIM).max()),
        peak_speed_rad_s=float(abs(v).max()),
        clipped_samples=saturated,
    )
    return report, dict(q=q, v=v, tau=tau, pair=pair)


def update(ref, trial, ff):
    _, qd, vd, _ = ref
    err = qd - trial["q"]
    derr = vd - trial["v"]
    # Noncausal smoothing/preview are applied between passes only.
    correction = KP * err + KD * derr
    smooth = gaussian_filter1d(correction, 28, axis=0, mode="nearest")
    preview = np.minimum(np.arange(len(qd)) + 12, len(qd) - 1)
    new = ff + 0.65 * smooth[preview]
    new[:105] = np.mean(new[105:165], axis=0)
    new[-110:] = np.mean(new[-180:-110], axis=0)
    return np.clip(gaussian_filter1d(new, 11, axis=0, mode="nearest"), -0.70 * LIM, 0.70 * LIM)


def reference_digest(ref):
    # Hash stable, ordered reference arrays; never unpickle learned input.
    h = hashlib.sha256()
    for a in ref:
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def train(out, rounds):
    out.mkdir(exist_ok=True, parents=True)
    ref = reference()
    sim = Mj()
    ff = np.zeros_like(ref[1])
    records = []
    for k in range(rounds + 1):
        r, trial = rollout(sim, ref, ff)
        print(
            k,
            *(
                round(float(r[n]), 4)
                for n in (
                    "center_rms_mm",
                    "tip_rms_mm",
                    "gap_rms_mm",
                    "z_rms_mm",
                    "peak_speed_rad_s",
                    "peak_fraction",
                )
            ),
            flush=True,
        )
        records.append(r)
        if k == rounds:
            break
        ff = update(ref, trial, ff)
    sim.close()
    np.save(out / "policy.npy", ff, allow_pickle=False)
    sha = hashlib.sha256((out / "policy.npy").read_bytes()).hexdigest()
    (out / "training.json").write_text(
        json.dumps(
            dict(
                engine="MuJoCo",
                dt=DT,
                iterations=rounds,
                sha256=sha,
                reference=reference_digest(ref),
                runs=records,
            ),
            indent=2,
        )
        + "\n"
    )
    print(sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--rounds", type=int, default=6)
    args = p.parse_args()
    train(args.out, args.rounds)
