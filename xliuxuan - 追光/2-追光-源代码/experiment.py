"""Deterministic scene generator, camera queue, closed loop and training."""
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from neck import MuJoCo, Servo
from sight import Frame, Tracker, project, design, errors, SIZE, LIMIT_AGE

PERIOD = 5                    # outer loop and trace resolution, ms
WARMUP = 500                  # ms excluded only from tracking metrics
SECONDS = 8
TRAIN = tuple(range(100, 116))
CASES = ("patrol", "weave", "sparse", "turn", "drift", "gap", "park")
SEEDS = tuple(range(1201, 1213))
RIDGE = 0.015


@dataclass(frozen=True)
class Camera:
    fps: int
    start_ms: int
    end_ms: int
    drop: float
    sigma_px: float
    gaps: tuple = ()


def scenario(case, seed, seconds=SECONDS):
    """A 1 ms ground-truth grid. Training and evaluation use separate families."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * 1000) * .001
    phi = rng.uniform(-.8, .8, 3)
    ramp = np.sin(np.minimum(t / .70, 1.) * np.pi * .5) ** 2
    if case == "train":
        if seed not in TRAIN:
            raise ValueError("Unexpected training seed")
        periods = rng.uniform(1.9, 6.8, (2, 3))
        gains = rng.uniform([12., 3., 1.], [28., 8., 4.], (2, 3))
        phase = rng.uniform(-np.pi, np.pi, (2, 3))
        trace = (gains * np.sin(t[:, None, None] * 2 * np.pi / periods + phase)).sum(-1)
        y, p = trace[:, 0], .47 * trace[:, 1]
        camera = Camera(int(rng.integers(22, 35)), int(rng.integers(20, 75)),
                        int(rng.integers(90, 155)), rng.uniform(0, .12), rng.uniform(.35, 1.4))
    elif case in ("patrol", "gap"):
        # Identical target, noise and network draws. Only the blackout changes.
        y = 28 * np.sin(1.65 * t + phi[0]) + 6 * np.sin(2.75 * t + phi[1])
        p = 12 * np.sin(2.35 * t + phi[2])
        camera = Camera(25, 45, 145, .08, .8, ((3150, 3690),) if case == "gap" else ())
    elif case == "weave":
        y = 23 * np.sin(1.15 * t + .142 * t**2 + phi[0])
        p = 10 * np.sin(3.3 * t - .12 * t**2 + phi[2]) + 3 * np.cos(4.5 * t)
        camera = Camera(30, 55, 135, .07, 1.2)
    elif case == "sparse":
        y = 26 * np.sin(1.4 * t + phi[2]) * np.cos(.42 * t)
        p = 10 * np.sin(2.2 * t + phi[0])
        camera = Camera(18, 80, 188, .2, 1.7)
    elif case == "turn":
        # Deliberately discontinuous target velocity, never in training.
        y = 25 * (1 - 4 * np.abs(((t / 1.82 + .28 + phi[0] / 12) % 1.) - .5))
        p = 9 * np.sin(2.8 * t + phi[1])
        camera = Camera(24, 65, 145, .05, .9)
    elif case == "drift":
        # A reversal does not guarantee a fixed endpoint on the next pass.
        knots = np.cumsum(np.r_[0., rng.uniform(.72, 1.12, 12)])
        values = rng.uniform(13., 31., len(knots)) * (-1.)**np.arange(len(knots))
        values[0] = 0.
        y = np.interp(t, knots, values)
        p = 9 * np.sin(2.05 * t + phi[2]) + 3 * np.sin(4.95 * t)
        camera = Camera(23, 60, 165, .12, 1.1)
    elif case == "park":
        y = np.full_like(t, 10 + 4 * phi[0])
        p = np.full_like(t, 5 + 2 * phi[1])
        camera = Camera(30, 35, 95, .06, 1.3)
    else:
        raise ValueError(case)
    return np.radians(np.column_stack((y, p)) * ramp[:, None]), camera


def captures(camera, seed, duration):
    """The same schedule and noise draws are used by every control arm."""
    rng = np.random.default_rng(seed + 100000)
    schedule = {}
    for i in range(int(np.ceil(duration * camera.fps / 1000))):
        stamp = round(i * 1000 / camera.fps)
        delay = int(rng.integers(camera.start_ms, camera.end_ms + 1))
        offset = rng.normal(0., camera.sigma_px, 2)
        drop = rng.random() < camera.drop
        if not drop and not any(a <= stamp < b for a, b in camera.gaps):
            schedule[stamp] = (stamp + delay, offset)
    return schedule


def rollout(engine, spec, target, camera, seed, tracker, divisions=1, teaching=False):
    """Consume packets by arrival time. The tracker sees measured pixels only."""
    dt = .001 / divisions
    engine.reset()
    servo = Servo(spec, dt)
    ping = captures(camera, seed, len(target))
    queue, samples, training = [], [], []
    cmd = np.zeros(2)
    outside = 0
    peak_tau = peak_rate = 0.
    margin = np.inf
    for ms in range(len(target)):
        pos, vel = engine.state()
        if ms in ping:
            due, offset = ping[ms]
            xy = project(pos, target[ms])
            if xy is not None and np.all((xy + offset >= 0) & (xy + offset < SIZE)):
                frame = Frame(ms, xy + offset, pos.copy())
                heappush(queue, (due, ms, frame))
            else:
                outside += 1
        if ms % PERIOD == 0:
            while queue and queue[0][0] <= ms:
                tracker.receive(heappop(queue)[2], ms)
            cmd = tracker.command(ms)
            age = tracker.age(ms)
            samples.append((ms, *target[ms], *pos, *tracker.anchor, *cmd, age,
                            tracker.rejected, tracker.restarts))
            if teaching and 0 <= age <= LIMIT_AGE and len(tracker.past) >= 2:
                training.append((ms, design(tracker.basis, age), tracker.anchor))
        for sub in range(divisions):
            if sub:
                pos, vel = engine.state()
            tau = servo.step(cmd, pos, vel)
            peak_tau = max(peak_tau, abs(tau[0]), abs(tau[1]))
            engine.step(tau)
            q, v = engine.state()
            peak_rate = max(peak_rate, abs(v[0]), abs(v[1]))
            margin = min(margin, spec.stops[0] - abs(q[0]), spec.stops[1] - abs(q[1]))
    z = np.asarray(samples)
    series = dict(ms=z[:, 0], beacon=z[:, 1:3], head=z[:, 3:5], last=z[:, 5:7],
                  command=z[:, 7:9], age=z[:, 9], rejected=z[:, 10], restarts=z[:, 11])
    series["error"] = errors(series["beacon"], series["head"])
    values = series["error"][series["ms"] >= WARMUP]
    if not (np.isfinite(z).all() and np.isfinite(values).all() and margin > 0):
        raise ArithmeticError("Nonfinite state or joint limit exceeded")
    stats = dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)),
                 peak=float(values.max()), within3=float(np.mean(values <= 3.) * 100),
                 rate=float(peak_rate), torque=float(peak_tau), margin=float(np.degrees(margin)),
                 saturation=servo.saturations, outside=outside, rejected=tracker.rejected,
                 restarts=tracker.restarts)
    return series, stats, training


def train(spec):
    """Supervise angular increments using only MuJoCo training episodes.

    First estimate servo lag from issued vs executed bearings. Reference data
    labels are indexed into future *training* truth only after rollouts end.
    """
    engine = MuJoCo(spec)
    costs = np.zeros(24)
    offline = []
    for seed in TRAIN:
        truth, cam = scenario("train", seed)
        trace, _, pairs = rollout(engine, spec, truth, cam, seed, Tracker("hold"), teaching=True)
        for n in range(1, len(costs) + 1):
            residue = trace["head"][n:] - trace["command"][:-n]
            costs[n - 1] += np.mean(residue**2)
        offline.append((truth, pairs))
    lead = int(costs.argmin() + 1) * PERIOD
    x, y = [], []
    for truth, pairs in offline:
        for ms, matrix, anchor in pairs:
            if ms + lead < len(truth):
                x.append(matrix)
                y.append(truth[ms + lead] - anchor)
    x, y = np.vstack(x), np.concatenate(y)
    regularizer = RIDGE * np.eye(x.shape[1])
    weights = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    return dict(lead_ms=lead, weights=weights.tolist(), ridge=RIDGE, training_seeds=list(TRAIN),
                observations=len(y) // 2, sample_ms=PERIOD)
