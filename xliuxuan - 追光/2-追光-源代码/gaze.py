"""Run a reproducible sim-to-sim test of gaze control. No camera or hardware I/O."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiment import CASES, SEEDS, TRAIN, PERIOD, scenario, rollout, train
from neck import prepare, load, MuJoCo, Drake, COMMIT
from sight import MODES, Tracker

PLANTS = ("mj", "drake", "load")


def make_plant(label, spec, divisions):
    dt = .001 / divisions
    if label == "mj":
        return MuJoCo(spec, dt)
    return Drake(spec, dt, 1.15 if label == "load" else 1.)


def frozen(path):
    data = path.read_bytes()
    m = json.loads(data)
    w = np.asarray(m["weights"])
    if (w.shape != (18,) or not np.isfinite(w).all() or m["sample_ms"] != PERIOD
            or set(m["training_seeds"]) & set(SEEDS) or m["commit"] != COMMIT
            or not 0 < m["lead_ms"] <= 120):
        raise ValueError("Invalid weights or overlapping seeds")
    print("Frozen weights", sha256(data).hexdigest(), flush=True)
    return m["lead_ms"], w


def summarise(rows):
    result = []
    for plant, case, mode in dict.fromkeys((x["plant"], x["case"], x["mode"]) for x in rows):
        sub = [x for x in rows if (x["plant"], x["case"], x["mode"]) == (plant, case, mode)]
        item = dict(plant=plant, case=case, mode=mode, n=len(sub))
        # Average episode-level quantiles, never average away safety extremes.
        for metric in ("p50", "p95", "within3"):
            item[metric] = float(np.mean([x[metric] for x in sub]))
        for metric in ("peak", "rate", "torque", "margin"):
            op = min if metric == "margin" else max
            item[metric] = op(x[metric] for x in sub)
        for metric in ("saturation", "outside", "rejected", "restarts"):
            item[metric] = sum(x[metric] for x in sub)
        result.append(item)
    return result


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: (f"{x:.8f}" if isinstance(x, float) else x) for k, x in row.items()})


def evaluate(spec, out, plant_names, seeds, divisions):
    lead, w = frozen(out / "weights.json")
    w.setflags(write=False)
    rows = []
    for plant in plant_names:
        sim = make_plant(plant, spec, divisions)
        for case in CASES:
            for seed in seeds:
                truth, cam = scenario(case, seed)
                for mode in MODES:
                    trace, stats, _ = rollout(sim, spec, truth, cam, seed,
                                              Tracker(mode, lead, w), divisions)
                    row = dict(plant=plant, case=case, seed=seed, mode=mode, **stats)
                    rows.append(row)
                    if seed == SEEDS[0]:
                        np.savez_compressed(out / f"{plant}-{case}-{mode}.npz", **trace)
            print(plant, case, len(rows), "episodes complete", flush=True)
    summary = summarise(rows)
    for x in summary:
        print(f"{x['plant']:5}  {x['case']:7} {x['mode']:8}  "
              f"p95 {x['p95']:5.2f} deg   within 3 deg {x['within3']:5.1f}%")
    write(out / "episodes.csv", rows)
    write(out / "summary.csv", summary)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("fetch", "train", "test", "quick", "all", "half"))
    ap.add_argument("--data", type=Path, default=Path("assets"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    if args.action in ("fetch", "all", "quick"):
        prepare(args.data)
    if args.action == "fetch":
        return
    spec = load(args.data)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.action in ("train", "quick", "all"):
        if set(TRAIN) & set(SEEDS):
            raise ValueError("Seed overlap")
        model = dict(commit=COMMIT, **train(spec))
        (out / "weights.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf8")
        print("Fit", model["observations"], "pairs. Lead", model["lead_ms"], "ms.", flush=True)
    if args.action == "half":
        # Reuse the original weights at half the physics step. No retraining.
        dest = out / "half"
        dest.mkdir(exist_ok=True)
        (dest / "weights.json").write_bytes((out / "weights.json").read_bytes())
        evaluate(spec, dest, PLANTS, SEEDS[:2], 2)
    elif args.action == "quick":
        dest = out / "quick"
        dest.mkdir(exist_ok=True)
        (dest / "weights.json").write_bytes((out / "weights.json").read_bytes())
        evaluate(spec, dest, ("drake",), SEEDS[:1], 1)
    elif args.action != "train":
        evaluate(spec, out, PLANTS, SEEDS, 1)


if __name__ == "__main__":
    main()
