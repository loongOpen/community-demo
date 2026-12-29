"""Check a frozen policy in two engines; never adjust the policy in this script."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from learn import reference_digest, rollout
from motion import points, reference
from plant import Bullet, Mj


def require(v, reason):
    if not v:
        raise ValueError(reason)


def gravity(qs):
    sim = Mj()
    result = np.empty_like(qs)
    for i, q in enumerate(qs):
        sim.reset(q)
        result[i] = sim.d.qfrc_bias
    sim.close()
    return result


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(path):
    rec = json.loads((path / "training.json").read_text())
    policy = path / "policy.npy"
    require(rec["sha256"] == sha(policy), "policy changed before evaluation")
    ff = np.load(policy, allow_pickle=False)
    ff.setflags(write=False)
    ref = reference()
    t, q, w, target = ref
    require(q.shape == ff.shape and np.isfinite(ff).all(), "invalid policy")
    require(
        rec["reference"] == reference_digest(ref),
        "reference changed between training and evaluation",
    )
    strategies = {"pvt": np.zeros_like(q), "gravity": gravity(q), "ilc": ff}
    results = {"sha256": sha(policy), "scenarios": {}, "tip_fk_max_mm": {}}
    np.savez_compressed(path / "trajectory.npz", time=t, q=q, w=w, target=target)
    cases = [
        ("mj", Mj, {}),
        ("pb", Bullet, {}),
        ("pb_light", Bullet, {"scale": 0.85}),
        ("pb_heavy", Bullet, {"scale": 1.15}),
        ("mj_native", Mj, {"native": True}),
        ("mj_native_heavy", Mj, {"native": True, "scale": 1.15}),
    ]
    # The same path and learned torque table are used everywhere. A changed link mass
    # is not treated as evidence of carrying a real payload.
    for name, cls, opts in cases:
        sim = cls(**opts)
        try:
            comparison = results["scenarios"][name] = {}
            sample = []
            for idx in range(0, len(t), 120):
                sim.reset(q[idx])
                sample.append(abs(sim.tips() - points(q[idx : idx + 1])[0]).max())
            results["tip_fk_max_mm"][name] = float(max(sample) * 1e3)
            require(max(sample) < 1e-6, "engine and marker coordinates disagree")
            for kind, inputs in strategies.items():
                row, trace = rollout(sim, ref, inputs)
                tip_error = abs(sim.tips() - trace["pair"][-1]).max()
                require(tip_error < 1e-6, "terminal marker mismatch")
                comparison[kind] = row
                print(
                    name,
                    kind,
                    *(
                        round(row[k], 4)
                        for k in (
                            "tip_rms_mm",
                            "gap_rms_mm",
                            "z_rms_mm",
                            "peak_fraction",
                            "peak_speed_rad_s",
                        )
                    ),
                    flush=True,
                )
                np.savez_compressed(path / f"{name}_{kind}.npz", **trace)
        finally:
            sim.close()
    require(sha(policy) == rec["sha256"], "policy changed during evaluation")
    (path / "verification.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("run"))
    check(p.parse_args().out)
