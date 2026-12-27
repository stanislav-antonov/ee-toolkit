"""Tests for the ee package. Run from the repo root: python3 -m unittest discover tests"""
import contextlib
import io
import itertools
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ee import divider, eseries, loop, rc
from ee.__main__ import main
from ee.units import fmt, parse
from TPS23753_designer import DesignInputs, Designer


class TestUnits(unittest.TestCase):
    def test_parse(self):
        cases = {
            "4k7": 4.7e3, "4K7": 4.7e3, "4.7k": 4.7e3, "4.7 kΩ": 4.7e3, "2n2": 2.2e-9,
            "13.56M": 13.56e6, "13.56MHz": 13.56e6, "0R5": 0.5, "4R7": 4.7, "100R": 100,
            "100": 100, "1e-6": 1e-6, "10uF": 10e-6, "10µF": 10e-6, "10m": 10e-3,
            "1M": 1e6, "150pF": 150e-12, "3.3V": 3.3, "-5": -5, ".5": 0.5, "2k ohm": 2e3,
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertAlmostEqual(parse(text) / expected, 1, places=12)

    def test_parse_rejects(self):
        for text in ("", "k", "abc", "4,7k", "4.7k5", "4k7k", "10 mm", "1 2", "47 5"):
            with self.subTest(text), self.assertRaises(ValueError):
                parse(text)

    def test_fmt(self):
        cases = [
            ((1.59e-10, "F"), "159 pF"), ((4700, "Ω"), "4.7 kΩ"), ((999.9, "Hz"), "1 kHz"),
            ((13.56e6, "Hz", 4), "13.56 MHz"), ((0, "V"), "0 V"), ((-0.0052, "A"), "-5.2 mA"),
            ((100, ""), "100"), ((100e3, "Ω", 2), "100 kΩ"), ((0.44, "A"), "440 mA"),
        ]
        for args, expected in cases:
            with self.subTest(expected):
                self.assertEqual(fmt(*args), expected)


class TestESeries(unittest.TestCase):
    def test_table_sizes_and_known_values(self):
        for name, size in (("E6", 6), ("E12", 12), ("E24", 24), ("E48", 48), ("E96", 96)):
            self.assertEqual(len(set(eseries.SERIES[name])), size)
        self.assertEqual(eseries.SERIES["E6"], (1.0, 1.5, 2.2, 3.3, 4.7, 6.8))
        for v in (1.02, 1.21, 2.43, 2.49, 4.12, 4.99, 6.04, 8.06, 9.76):
            self.assertIn(v, eseries.SERIES["E96"])

    def test_nearest(self):
        self.assertEqual(eseries.nearest(14.8e-9, "E12"), 15e-9)
        self.assertEqual(eseries.nearest(80e3), 80.6e3)
        self.assertEqual(eseries.nearest(9.9e3, "E12"), 10e3)
        self.assertEqual(eseries.neighbours(4700, "E12"), (4700, 4700))

    def test_pairs_match_brute_force(self):
        for target, parallel in itertools.product((3456.0, 777.0, 1234.0), (False, True)):
            with self.subTest(target=target, parallel=parallel):
                parts = eseries.values(target / 100, target * 100, "E24")
                combine = (lambda a, b: a * b / (a + b)) if parallel else (lambda a, b: a + b)
                best = min(abs(combine(a, b) - target) for a in parts for b in parts)
                found = eseries.pairs(target, "E24", parallel)[0]
                self.assertAlmostEqual(abs(found[2] - target), best, places=6)


class TestDivider(unittest.TestCase):
    def test_feedback_with_fixed_upper(self):
        d = divider.design(3.3, vref=1.24, upper=41.2e3)[0]
        self.assertEqual(d.lower, 24.9e3)
        self.assertAlmostEqual(d.vout, 3.2917, places=4)

    def test_worst_case(self):
        d = divider.evaluate(3.3, 41.2e3, 24.3e3, vref=1.24, tol=0.01)
        self.assertAlmostEqual(d.vmin, 1.24 * (1 + 41.2 * 0.99 / (24.3 * 1.01)))
        self.assertAlmostEqual(d.vmax, 1.24 * (1 + 41.2 * 1.01 / (24.3 * 0.99)))

    def test_plain_divider(self):
        d = divider.design(2.5, vin=5)[0]
        self.assertEqual(d.upper, d.lower)
        self.assertAlmostEqual(d.current, 5 / (d.upper + d.lower))

    def test_free_search_matches_brute_force(self):
        parts = eseries.values(100, 100e3)
        best = min(abs(1.24 * (1 + u / low) - 3.3) for u in parts for low in parts
                   if 10e3 <= u + low <= 100e3)
        self.assertAlmostEqual(abs(divider.design(3.3, vref=1.24)[0].vout - 3.3), best, places=9)

    def test_impossible_targets(self):
        for kwargs in (dict(target=1, vref=1.24), dict(target=6, vin=5), dict(target=1),
                       dict(target=3.3, vref=1.24, vin=5)):
            with self.subTest(kwargs), self.assertRaises(ValueError):
                divider.design(**kwargs)


class TestRc(unittest.TestCase):
    def test_each_unknown(self):
        self.assertAlmostEqual(rc.solve_rc(r=1e3, c=159.155e-9).f, 1000, places=1)
        self.assertAlmostEqual(rc.solve_rc(f=1e3, c=4.7e-9).r, 33863, delta=1)
        self.assertAlmostEqual(rc.solve_rc(f=1e3, r=1e3).c * 1e9, 159.155, places=2)
        self.assertAlmostEqual(rc.solve_lc(l=1.2e-6, f=13.56e6).c * 1e12, 114.8, places=1)
        self.assertAlmostEqual(rc.solve_lc(l=1.2e-6, c=114.8e-12).f / 13.56e6, 1, places=3)
        self.assertAlmostEqual(rc.solve_lc(c=114.8e-12, f=13.56e6).l * 1e6, 1.2, places=3)

    def test_needs_two_positive_values(self):
        for kwargs in (dict(r=1), dict(r=1, c=1, f=1), dict(r=0, c=1)):
            with self.subTest(kwargs), self.assertRaises(ValueError):
                rc.solve_rc(**kwargs)


class TestLoop(unittest.TestCase):
    def test_integrator(self):
        m = loop.margins(lambda w: 2 * np.pi * 1e3 / (1j * w))
        self.assertAlmostEqual(m.crossover, 1e3, delta=0.1)
        self.assertAlmostEqual(m.phase_margin, 90, places=3)
        self.assertIsNone(m.gain_margin)

    def test_three_equal_poles(self):
        # K / (1 + jx)^3 reaches -180 deg at x = sqrt(3), where the gain is K / 8
        m = loop.margins(lambda w: 4 / (1 + 1j * w / (2 * np.pi * 1e3)) ** 3)
        self.assertAlmostEqual(m.phase_crossover, 1e3 * 3 ** 0.5, delta=0.5)
        self.assertAlmostEqual(m.gain_margin, 20 * np.log10(2), places=3)
        x = (4 ** (2 / 3) - 1) ** 0.5
        self.assertAlmostEqual(m.crossover, 1e3 * x, delta=0.5)
        self.assertAlmostEqual(m.phase_margin, 180 - 3 * np.degrees(np.arctan(x)), places=2)

    def test_unstable_loop_has_negative_margins(self):
        m = loop.margins(lambda w: 16 / (1 + 1j * w / (2 * np.pi * 1e3)) ** 3)
        self.assertLess(m.phase_margin, 0)
        self.assertLess(m.gain_margin, 0)

    def test_no_crossing(self):
        self.assertEqual(loop.margins(lambda w: 0.5), (None, None, None, None))

    def test_poe_design(self):
        # Checked separately for R_ZCTL = 348 ohm, so pinned to that value
        d = Designer(DesignInputs(R_ZCTL=348))
        m = loop.margins(lambda w: -d.fb(w))
        self.assertAlmostEqual(m.crossover, 5479, delta=5)
        self.assertAlmostEqual(m.phase_margin, 50.2, delta=0.1)
        self.assertAlmostEqual(m.gain_margin, 22.7, delta=0.1)


class TestCommandLine(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_commands(self):
        for argv, expected in (
            (("near", "14.8n", "--series", "E12"), "15 n"),
            (("div", "3.3", "--ref", "1.24", "--upper", "41.2k"), "24.9 k"),
            (("rc", "--f", "1k", "--c", "4n7"), "33.86 kΩ"),
            (("lc", "--f", "13.56M", "--l", "1.2u"), "114.8 pF"),
        ):
            with self.subTest(argv):
                code, out, _ = self.run_cli(*argv)
                self.assertEqual(code, 0)
                self.assertIn(expected, out)

    def test_errors_are_readable(self):
        code, _, err = self.run_cli("div", "1", "--ref", "1.24")
        self.assertEqual(code, 1)
        self.assertIn("above vref", err)


if __name__ == "__main__":
    unittest.main()
