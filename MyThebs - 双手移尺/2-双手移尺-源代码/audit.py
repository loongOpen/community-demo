"""Cross-check trial summaries and replay the arm angles in the source whole-body MJCF."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from motion import CFG, LIM, MODELS, NAMES, RANGE, ROOT, WIDTH, points

if (ROOT / "deps").is_dir():
    sys.path.insert(0, str(ROOT / "deps"))


def check(path, geometry):
    meta = json.loads((path / "verification.json").read_text())
    training = json.loads((path / "training.json").read_text())
    policy_id = hashlib.sha256((path / "policy.npy").read_bytes()).hexdigest()
    if policy_id != meta["sha256"] or policy_id != training["sha256"]:
        raise ValueError("Torque table digest mismatch")
    target = np.load(path / "trajectory.npz")["target"]
    speed = np.array([CFG[n]["maxSpeed"] for n in NAMES])
    max_speed = max_torque = 0.0
    clearance = float("inf")
    cases = checked = 0
    for name, records in meta["scenarios"].items():
        for method, report in records.items():
            with np.load(path / f"{name}_{method}.npz") as src:
                q, v, tau, h = [src[n] for n in ("q", "v", "tau", "pair")]
            for x in [q, v, tau, h]:
                if not np.isfinite(x).all():
                    raise ValueError(name)
            if not np.allclose(h, points(q), atol=1e-10, rtol=0):
                raise ValueError("FK")
            delta = h - target
            dist = np.linalg.norm(delta, axis=2) * 1000
            gap = (np.linalg.norm(h[:, 0] - h[:, 1], axis=1) - WIDTH) * 1000
            z = 1000 * (h[:, 0, 2] - h[:, 1, 2])

            def rms(x):
                return np.sqrt(np.mean(x * x))

            values = dict(
                center_rms_mm=rms(np.linalg.norm(delta.mean(1), axis=1) * 1e3),
                tip_rms_mm=rms(dist),
                gap_rms_mm=rms(gap),
                z_rms_mm=rms(z),
                tip_max_mm=dist.max(),
                gap_max_mm=abs(gap).max(),
                z_max_mm=abs(z).max(),
                peak_torque_nm=abs(tau).max(),
                peak_speed_rad_s=abs(v).max(),
                peak_fraction=(abs(tau) / LIM).max(),
            )
            for k, value in values.items():
                if not np.isclose(value, report[k], rtol=1e-10, atol=1e-9):
                    raise ValueError((name, method, k))
                checked += 1
            max_speed = max(max_speed, float((abs(v) / speed).max()))
            max_torque = max(max_torque, float((abs(tau) / LIM).max()))
            clearance = min(
                clearance, float((q - RANGE[:, 0]).min()), float((RANGE[:, 1] - q).min())
            )
            cases += 1
    if max_speed > 1 or max_torque > 1 or clearance < 0:
        raise ValueError("joint limit")
    if cases != 18:
        raise ValueError("missing result")
    summary = dict(
        cases=cases,
        metrics_checked=checked,
        max_speed_fraction=max_speed,
        max_torque_fraction=max_torque,
        minimum_joint_margin_rad=clearance,
    )
    if geometry:
        import mujoco as mj

        meshes = {p.name: p.read_bytes() for p in (MODELS / "meshes").glob("*.STL")}
        m = mj.MjModel.from_xml_string(
            (MODELS / "AzureLoong.xml").read_text("utf8"), assets=meshes
        )
        d = mj.MjData(m)
        ids = [m.joint(n).qposadr[0] for n in NAMES]
        counts = {}
        for scenario in meta["scenarios"]:
            q = np.load(path / (scenario + "_ilc.npz"))["q"]
            occupied = 0
            for pose in q:
                d.qpos[ids] = pose
                mj.mj_forward(m, d)
                occupied += int(d.ncon > 0)
            counts[scenario] = {"samples": len(q), "with_contacts": occupied}
        summary["static_replay"] = counts
    print(json.dumps(summary, indent=1))
    (path / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=Path("run"))
    a.add_argument("--geometry", action="store_true")
    args = a.parse_args()
    check(args.out, args.geometry)
