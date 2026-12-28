"""Independent integrity checks on run outputs. Execute after 'all' and 'half'."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import argparse
import csv
import itertools
import json
import math


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def read(folder, count):
    episodes = table(folder / "episodes.csv")
    runs = {}
    groups = defaultdict(list)
    for r in episodes:
        key = (r["plant"], r["case"], r["mode"], int(r["seed"]))
        check(key not in runs, f"Repeated episode {key}")
        d = {k: float(v) for k, v in r.items() if k not in ("plant", "case", "mode", "seed")}
        check(all(map(math.isfinite, d.values())), f"Nonfinite {key}")
        check(0 <= d["p50"] <= d["p95"] <= d["peak"] <= 180, f"Quantiles {key}")
        check(0 <= d["within3"] <= 100, f"Proportion {key}")
        check(d["margin"] > 0 and 0 <= d["torque"] <= 26 and d["rate"] <= 109.8, f"Limits {key}")
        check(d["saturation"] == 0 and d["outside"] == 0, f"Unexpected saturation or loss {key}")
        runs[key] = d
        groups[key[:3]].append(d)
    expected = set(itertools.product(
        ("mj", "drake", "load"),
        ("patrol", "weave", "sparse", "turn", "drift", "gap", "park"),
        ("hold", "linear", "learned", "guarded"),
        range(1201, 1201 + count)))
    check(runs.keys() == expected, "Incomplete evaluation grid")
    seen = set()
    for s in table(folder / "summary.csv"):
        g = s["plant"], s["case"], s["mode"]
        check(g in groups and g not in seen and int(s["n"]) == count, f"Summary shape {g}")
        seen.add(g)
        reducers = dict(p50=mean, p95=mean, within3=mean, margin=min, peak=max, rate=max,
                        torque=max, saturation=sum, outside=sum, rejected=sum, restarts=sum)
        for name, fn in reducers.items():
            delta = abs(fn(r[name] for r in groups[g]) - float(s[name]))
            check(delta < 2e-7, f"Inconsistent summary {g} {name}")
    check(seen == groups.keys(), "Missing group")
    return runs


def audit(folder):
    data = (folder / "weights.json").read_bytes()
    check(data == (folder / "half/weights.json").read_bytes(), "Weights changed for half step")
    m = json.loads(data)
    check(m["training_seeds"] == list(range(100, 116)), "Unexpected training set")
    check(len(m["weights"]) == 18 and all(map(math.isfinite, m["weights"])), "Bad coefficients")
    all_runs, tight = read(folder, 12), read(folder / "half", 2)
    print(f"{len(all_runs)} episodes and {len(tight)} half-step repeats verified.")
    worst = max(abs(all_runs[k]["p95"] - row["p95"]) for k, row in tight.items())
    print(f"Maximum per-episode P95 change with half time step = {worst:.4f} deg")
    print("On Drake, lower P95 than hold / linear / learned for the same seed")
    for case in ("patrol", "weave", "sparse", "turn", "drift", "gap", "park"):
        def p95(mode, seed):
            return all_runs["drake", case, mode, seed]["p95"]
        print(case, [sum(p95("guarded", i) < p95(mode, i) for i in range(1201, 1213))
                     for mode in ("hold", "linear", "learned")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=Path("out"))
    audit(ap.parse_args().folder)
