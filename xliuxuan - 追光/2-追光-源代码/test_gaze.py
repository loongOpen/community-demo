"""Run after python gaze.py fetch. Only local assets are used in tests."""
from pathlib import Path
import unittest
import tempfile

import numpy as np

from neck import FILES, load, MuJoCo, Drake, Servo, verified
from sight import CENTRE, Frame, Tracker, errors, project, rotation, unproject
from experiment import SEEDS, TRAIN, captures, rollout, scenario
from gaze import frozen


class Optics(unittest.TestCase):
    def test_projection_uses_both_axes(self):
        pose = np.radians([45., -18.])
        np.testing.assert_allclose(project(pose, pose), CENTRE)
        np.testing.assert_allclose(project([0, 0], np.radians([10, 0])),
                                   [319.5 - 390*np.tan(np.radians(10)), 179.5])
        self.assertLess(project(pose, np.radians([45., 0.]))[1], CENTRE[1])
        self.assertIsNone(project(pose, np.radians([-135., 0.])))

    def test_inverse(self):
        rng = np.random.default_rng(44)
        for _ in range(100):
            pose = rng.uniform([-.95, -.42], [.95, .42])
            target = pose + rng.uniform(-.18, .18, 2)
            np.testing.assert_allclose(unproject(pose, project(pose, target)), target, atol=2e-15)

    def test_error_is_an_angle(self):
        x = np.radians([[0, 0], [0, 60], [0, 0]])
        y = np.radians([[0, 20], [180, 60], [90, 0]])
        np.testing.assert_allclose(errors(x, y), [20., 60., 90.])


class Causality(unittest.TestCase):
    def test_order_expiry_and_malformed_inputs(self):
        tr = Tracker("hold")
        self.assertTrue(tr.receive(Frame(90, CENTRE, np.array([.1, .25])), 148))
        for stamp in (10, 90, 300, -10):
            self.assertFalse(tr.receive(Frame(stamp, CENTRE, np.zeros(2)), 180))
        self.assertFalse(tr.receive(Frame(100, CENTRE, np.zeros(2)), 331))
        for bad in ([np.nan, 5], [-1, 8], [1, 360], [1, 8, 0]):
            self.assertFalse(tr.receive(Frame(140, bad, np.zeros(2)), 200))
        self.assertEqual(tr.rejected, 9)
        np.testing.assert_allclose(tr.command(340), [.1, .25])

    def test_freeze_and_reacquire(self):
        tr = Tracker("linear", 100)
        for k in range(4):
            tr.receive(Frame(k * 50, CENTRE, np.array([k * .03, 0.])), k * 50 + 50)
        np.testing.assert_allclose(tr.command(350), [.27, 0.], atol=1e-12)
        np.testing.assert_array_equal(tr.command(350), tr.command(780))
        tr.receive(Frame(770, CENTRE, np.array([-.12, .1])), 850)
        np.testing.assert_allclose(tr.command(850), [-.12, .1])
        self.assertEqual(tr.restarts, 1)
        self.assertEqual(len(tr.past), 1)

    def test_extreme_extrapolation_is_bounded(self):
        tr = Tracker("guarded", 105, np.full(18, 1e6))
        for i in range(4):
            tr.receive(Frame(i*40, CENTRE, np.array([i*.1, i*.08])), i*40)
        self.assertTrue(np.all(np.abs(tr.command(140)-tr.anchor) <= np.radians([19., 13.])+1e-10))

    def test_stationary_target_avoids_noise_amplification(self):
        tr = Tracker("guarded", 105, np.ones(18))
        for i in range(9):
            tr.receive(Frame(i*40, CENTRE, np.array([.01 * (i % 2), .05])), i*40)
        np.testing.assert_allclose(tr.command(400), [0., .05], atol=1e-12)

    def test_turn_limit_and_expiry(self):
        tr = Tracker("guarded", 105, np.ones(18))
        for k, val in enumerate([0., .045, .09, .135, .09]):
            tr.receive(Frame(k*40, CENTRE, np.array([val, 0.])), k*40)
        self.assertIn((0, 1), tr.ends)
        for k in range(5, 88):
            tr.receive(Frame(k*40, CENTRE, np.array([.09, 0.])), k*40)
        self.assertFalse(tr.ends)

    def test_same_schedule_outside_blackout(self):
        seed = SEEDS[0]
        a, c = scenario("patrol", seed)
        b, d = scenario("gap", seed)
        np.testing.assert_array_equal(a, b)
        normal, gaps = captures(c, seed, len(a)), captures(d, seed, len(b))
        self.assertTrue(set(normal)-set(gaps))
        self.assertEqual({t for t in normal if not 3150 <= t < 3690}, set(gaps))
        for t in gaps:
            self.assertEqual(normal[t][0], gaps[t][0])
            np.testing.assert_array_equal(normal[t][1], gaps[t][1])

    def test_reject_bad_artifacts(self):
        self.assertFalse(set(TRAIN) & set(SEEDS))
        with self.assertRaises(ValueError):
            verified(next(iter(FILES)), b"corrupted")
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "weights.json"
            p.write_text('{"weights":[1,2]}', encoding="utf8")
            with self.assertRaises(ValueError):
                frozen(p)


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load(Path("assets"))

    def test_conservative_stops_and_servo(self):
        s = self.spec
        np.testing.assert_allclose(s.stops, [1.5708, .7854])
        np.testing.assert_allclose(s.cap, [26, 26])
        np.testing.assert_allclose(s.gear, [4., 4.])
        servo = Servo(s, .001)
        for _ in range(1000):
            tau = servo.step([3., -3.], np.zeros(2), np.zeros(2))
        np.testing.assert_allclose(servo.reference, servo.soft * [1., -1.])
        np.testing.assert_allclose(tau, [26., -26.])
        self.assertGreater(servo.saturations, 0)

    def test_mjcf_defaults_and_pose(self):
        sim = MuJoCo(self.spec)
        np.testing.assert_allclose(sim.model.dof_frictionloss, [2., 2.])
        np.testing.assert_allclose(sim.model.dof_damping, [.1, .1])
        np.testing.assert_allclose(sim.model.dof_armature, self.spec.reflected)
        sim.data.qpos[:] = [.43, -.21]
        sim.lib.mj_forward(sim.model, sim.data)
        pose = sim.data.body("Link_head_pitch").xmat.reshape(3, 3)
        np.testing.assert_allclose(pose, rotation([.43, -.21]), atol=1e-10)
        sim.step(np.array([4., -8.]))
        np.testing.assert_allclose(sim.data.ctrl, [1., -2.])

    def test_drake_pose_and_head_load(self):
        for scale in (1., 1.15):
            sim = Drake(self.spec, load_factor=scale)
            p = sim.plant
            p.SetPositions(sim.ctx, np.array([.43, -.21]))
            body = p.GetBodyByName("Link_head_pitch")
            self.assertAlmostEqual(body.default_mass(), 1.3943 * scale)
            pose = p.EvalBodyPoseInWorld(sim.ctx, body).rotation().matrix()
            np.testing.assert_allclose(pose, rotation([.43, -.21]), atol=1e-10)

    def test_deterministic_restart(self):
        seed = SEEDS[0]
        truth, cam = scenario("patrol", seed, seconds=1)
        for sim in (MuJoCo(self.spec), Drake(self.spec)):
            trace, stats, _ = rollout(sim, self.spec, truth, cam, seed, Tracker("linear", 105))
            again, _, _ = rollout(sim, self.spec, truth, cam, seed, Tracker("linear", 105))
            np.testing.assert_array_equal(trace["head"], again["head"])
            self.assertGreater(np.ptp(trace["head"][:, 0]), .1)
            self.assertEqual(stats["saturation"], 0)

    def test_no_future_target_access(self):
        seed = SEEDS[0]
        truth, cam = scenario("weave", seed, seconds=1)
        other = truth.copy()
        other[600:] *= -1
        sim = MuJoCo(self.spec)
        views = []
        for path in (truth, other):
            tr = Tracker("guarded", 105, np.ones(18))
            series, _, _ = rollout(sim, self.spec, path, cam, seed, tr)
            views.append(series)
        before_delivery = views[0]["ms"] < 600 + cam.start_ms
        for key in ("head", "command", "last"):
            np.testing.assert_array_equal(views[0][key][before_delivery], views[1][key][before_delivery])
        self.assertFalse(np.array_equal(views[0]["command"], views[1]["command"]))


if __name__ == "__main__":
    unittest.main()
