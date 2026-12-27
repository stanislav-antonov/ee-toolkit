"""Tests for ee.mc. Run from the repo root: python3 -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ee.divider import evaluate, feedback_vout
from ee.mc import between, run, tol
from examples.poe_loop_tolerance import FITTED, analyse, loop_margins
from TPS23753_designer import DesignInputs, Designer


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_uniform_tolerance(self):
        x = tol(100, 0.05)(self.rng, 100000)
        self.assertGreaterEqual(x.min(), 95)
        self.assertLessEqual(x.max(), 105)
        self.assertAlmostEqual(x.mean(), 100, delta=0.05)
        self.assertAlmostEqual(x.std(), 5 / 3 ** 0.5, delta=0.03)

    def test_normal_tolerance_stays_in_band(self):
        x = tol(100, 0.05, normal=True)(self.rng, 100000)
        self.assertGreaterEqual(x.min(), 95)
        self.assertLessEqual(x.max(), 105)
        self.assertAlmostEqual(x.std(), 5 / 3, delta=0.03)

    def test_between(self):
        x = between(2, 4)(self.rng, 10000)
        self.assertTrue(((x >= 2) & (x <= 4)).all())
        with self.assertRaises(ValueError):
            between(4, 2)


class TestRun(unittest.TestCase):
    def test_divider_stays_inside_worst_case(self):
        limits = evaluate(3.3, 41.2e3, 24.3e3, vref=1.24, tol=0.01)
        r = run(feedback_vout, {"upper": tol(41.2e3, 0.01), "lower": tol(24.3e3, 0.01), "vref": 1.24}, 5000)
        v = r.values("result")
        self.assertGreaterEqual(v.min(), limits.vmin)
        self.assertLessEqual(v.max(), limits.vmax)
        self.assertAlmostEqual(r.percentile("result", 50), limits.vout, delta=0.002)

    def test_seed_repeats(self):
        def go(seed):
            return run(lambda x: x, {"x": tol(1, 0.1)}, 50, seed).values("result")
        self.assertTrue((go(1) == go(1)).all())
        self.assertFalse((go(1) == go(2)).all())

    def test_fractions_and_worst(self):
        r = run(lambda x: {"y": 2 * x}, {"x": between(0, 1)}, 20000)
        self.assertAlmostEqual(r.below("y", 0.5), 0.25, delta=0.01)
        self.assertAlmostEqual(r.above("y", 0.5), 0.75, delta=0.01)
        parts, value = r.worst("y")
        self.assertAlmostEqual(parts["x"] * 2, value)
        self.assertEqual(value, r.values("y").min())
        self.assertEqual(r.worst("y", lowest=False)[1], r.values("y").max())

    def test_sensitivity(self):
        r = run(lambda a, b, c: 10 * a - b, {"a": between(0, 1), "b": between(0, 1), "c": 5}, 5000)
        ranked = r.sensitivity("result")
        self.assertEqual([name for name, _ in ranked], ["a", "b"])  # the constant is left out
        self.assertGreater(ranked[0][1], 0.98)
        self.assertLess(ranked[1][1], 0)

    def test_missing_results(self):
        def func(x):
            if x < 0.25:
                raise ValueError("too low")
            return {"y": None if x < 0.5 else x}
        r = run(func, {"x": between(0, 1)}, 4000)
        self.assertAlmostEqual(r.missing("y") / 4000, 0.5, delta=0.03)
        self.assertAlmostEqual(len(r.errors) / 4000, 0.25, delta=0.03)
        self.assertGreaterEqual(r.percentile("y", 0), 0.5)
        self.assertIn("missing", r.report())

    def test_all_trials_failing_is_an_error(self):
        def func(x):
            raise ValueError("broken")
        with self.assertRaisesRegex(ValueError, "broken"):
            run(func, {"x": 1}, 10)


class TestPoeExample(unittest.TestCase):
    def test_part_changes_match_a_full_redesign(self):
        nominal = Designer()
        parts = dict(FITTED, R_CS=1.05, L_P=280e-6, CTR_2mA=0.95)
        rebuilt = Designer(DesignInputs(R_CS=1.05, L_P=280e-6, CTR_2mA=0.95))
        for name in ("K_MPS", "RHPZ"):
            expected = dict(K_MPS=nominal.K_MPS / 1.05, RHPZ=nominal.RHPZ * 310 / 280)[name]
            self.assertAlmostEqual(getattr(rebuilt, name) / expected, 1, places=9)
        self.assertEqual(loop_margins(nominal, **parts), loop_margins(rebuilt, **parts))

    def test_spread_brackets_the_nominal_result(self):
        fitted, result = analyse(21.6, trials=300)
        self.assertLess(result.percentile("phase margin", 1), fitted["phase margin"])
        self.assertGreater(result.percentile("phase margin", 99), fitted["phase margin"])
        self.assertEqual(result.sensitivity("phase margin")[0][0], "CTR_2mA")


if __name__ == "__main__":
    unittest.main()
