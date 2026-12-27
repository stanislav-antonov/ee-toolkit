"""Tests for the TPS23753 designer, including the 3.3 V / 7 W example in TI SLVA305C.

Run from the repo root:  python3 -m unittest discover tests
"""
import contextlib
import io
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ee import eseries
from examples.board_3v3_3w import board
from TPS23753_designer import DesignInputs, Designer, main


def design(v_out=3.3, p_out=3, **changes):
    return Designer(DesignInputs(v_out, p_out, **changes))


def ti_example(**changes):
    values = dict(
        V_OUT_NOM=3.3, P_OUT_MAX=7, I_OUT_MAX=2.15, V_IN_MIN=21.6, V_IN_MAX=57,
        V_IN_DROP=1.6,                 # TI rounds the minimum input down to 20 V
        D_MAX=0.6, R_CS_EST=0.5,       # gives TI's 0.831 V primary drop
        L_P=155e-6, N_PS=5.26, N_PB=1.5, L_LKG=4e-6,
        R_CS=0.56, C_SN=10e-9, C_IN2=1e-6, C_OUT2=94e-6,
        R_FBU=41.2e3, R_FBL=24.3e3, I_LED_OPTO=2e-3, R_OB=402, R_CTL=2e3,
        F_OPTO=None, F0=5.5e3, C_CTL=47e-9, R_ZCTL=249,
    )
    values.update(changes)
    return Designer(DesignInputs(**values))


# Not compared: TI's note gives 5.5 uH for L_IN and the script 6.9 uH. The PDF
# text does not show how TI got there.
TI_EXPECTED = {
    # name: (TI value, relative tolerance)
    "R_FRS_E": (60e3, 0.01),
    "R_BLNK_E": (80e3, 0.01),
    "I_IN": (0.415, 0.01),
    "V_DROP_PRIMARY": (0.831, 0.01),
    "V_DROP_BIAS": (0.75, 0.01),
    "N_PS_E": (7.77, 0.01),
    "D": (0.504, 0.01),
    "I_DCFB_MAX": (0.45, 0.02),
    "I_PRI_STEP": (0.89, 0.02),
    "DELTA_I_L_PRIMARY": (0.25, 0.02),
    "I_PRIMARY_PEAK": (1.0, 0.03),
    "V_SPIKE": (141, 0.03),
    "R_SN_E": (80e3, 0.01),
    "V_DS_MAX": (101, 0.01),
    "C_IN2_E": (0.89e-6, 0.02),
    "I_SEC_STEP": (4.34, 0.02),
    "I_SECONDARY_PEAK": (5.34, 0.02),
    "DELTA_I_L_SECONDARY": (2.0, 0.03),
    "C_OUT_MIN": (90.4e-6, 0.05),
    "R_FBL_E": (24.8e3, 0.01),
    "R_OB_E": (405, 0.01),
    "R_CTL_E": (1.94e3, 0.01),
    "K_MPS": (4.66, 0.01),
    "R_LOAD": (1.56, 0.01),
    "RHPZ": (21.6e3, 0.02),
    "C_CTL_E": (50.3e-9, 0.03),
    "G_MO": (0.772, 0.03),
}


class TestTiExample(unittest.TestCase):
    def test_calculated_values(self):
        d = ti_example()
        for name, (expected, tolerance) in TI_EXPECTED.items():
            with self.subTest(name):
                self.assertAlmostEqual(getattr(d, name) / expected, 1, delta=tolerance)

    def test_gmo_after_raising_r_zctl(self):
        self.assertAlmostEqual(ti_example(R_ZCTL=402).G_MO, 0.804, delta=0.02)

    def test_integrator_capacitors(self):
        # TI's first pass: R_IZ = 12.1 kΩ gives 11.9 nF and 240 pF
        d = ti_example(R_IZ=12.1e3)
        self.assertAlmostEqual(d.C_IZ_E / 11.9e-9, 1, delta=0.02)
        self.assertAlmostEqual(d.C_IP_E / 240e-12, 1, delta=0.02)

    def test_loop_with_ti_final_parts(self):
        # TI's model: 5.3 kHz crossover, about 50° phase margin
        m = ti_example(R_ZCTL=402, R_IZ=7.15e3, C_IZ=11.9e-9, C_IP=100e-12).margins()
        self.assertAlmostEqual(m.crossover, 5.3e3, delta=300)
        self.assertAlmostEqual(m.phase_margin, 50, delta=5)

    def test_automatic_parts_are_close_to_ti(self):
        d = design(3.3, 7)
        self.assertAlmostEqual(d.N_PS / 5.26, 1, delta=0.1)
        self.assertAlmostEqual(d.L_P / 155e-6, 1, delta=0.1)
        self.assertAlmostEqual(d.R_OB / 402, 1, delta=0.02)
        self.assertAlmostEqual(d.R_CTL / 2e3, 1, delta=0.05)


class TestAutomaticDesign(unittest.TestCase):
    CASES = [(3.3, 1), (3.3, 3), (3.3, 7), (5, 2), (5, 7), (5, 10), (12, 7), (24, 10)]

    def test_designs_meet_their_targets(self):
        for v_out, p_out in self.CASES:
            with self.subTest(v_out=v_out, p_out=p_out):
                d = design(v_out, p_out)
                self.assertEqual([w for w in d.warnings if "TLV431" not in w], [])
                self.assertAlmostEqual(d.V_OUT_SET / v_out, 1, delta=0.005)
                self.assertLessEqual(d.R_CS, d.R_CS_MAX)
                self.assertLessEqual(d.DELTA_V_OUT, d.V_OUT_RIPPLE)
                for v_in in np.linspace(d.V_IN_MIN, d.V_IN_MAX, 5):
                    self.assertGreaterEqual(d.phase_margin(v_in), 50)
                    self.assertGreaterEqual(d.gain_margin(v_in), 10)

    def test_optocoupler_limits_hold_at_every_corner(self):
        d = design(5, 7)
        self.assertLess(d.CTR_LOW, d.CTR)
        self.assertGreater(d.CTR_HIGH, 1.4 * d.CTR_LOW)
        for v_in in (d.V_IN_MIN, d.V_IN_MAX):
            for ctr in (d.CTR_LOW, d.CTR_HIGH):
                for esr in (d.C_OUT1_ESR / 5, d.C_OUT1_ESR):
                    self.assertGreaterEqual(d.phase_margin(v_in, CTR=ctr, C_OUT1_ESR=esr), 45)

    def test_parts_are_preferred_values(self):
        d = design(5, 7)
        for name, series in (("R_CS", "E24"), ("R_FBU", "E96"), ("R_IZ", "E96"), ("C_CTL", "E12"), ("C_OUT2", "E6")):
            with self.subTest(name):
                self.assertAlmostEqual(eseries.nearest(getattr(d, name), series) / getattr(d, name), 1)

    def test_optocoupler_requirements_change_the_design(self):
        for ctr in (0.5, 1.5):
            with self.subTest(ctr=ctr):
                d = design(5, 7, CTR=ctr)
                self.assertLessEqual(d.CTR_LOW, 1.02 * ctr)
                self.assertEqual(d.warnings, [])


class TestFixedParts(unittest.TestCase):
    def test_a_fixed_part_is_kept_and_the_rest_follows(self):
        free, fixed = design(5, 7), design(5, 7, R_CS=0.33, L_P=220e-6)
        self.assertEqual((fixed.R_CS, fixed.L_P), (0.33, 220e-6))
        self.assertNotEqual(fixed.R_IZ, free.R_IZ)
        self.assertGreaterEqual(fixed.phase_margin(), 50)

    def test_one_fixed_feedback_resistor(self):
        for part in ({"R_FBU": 41.2e3}, {"R_FBL": 10e3}):
            with self.subTest(part):
                self.assertAlmostEqual(design(5, 7, **part).V_OUT_SET, 5, delta=0.05)

    def test_bad_parts_give_warnings(self):
        for part, text in (({"R_CS": 1.0}, "R_CS"), ({"C_OUT2": 10e-6}, "output ripple"),
                           ({"R_FBU": 41.2e3, "R_FBL": 10e3}, "feedback resistors"),
                           ({"R_OB": 2.2e3, "R_CTL": 2e3}, "light load"), ({"N_PS": 9}, "slope compensation"),
                           ({"C_CTL": 68e-9}, "C_CTL"), ({"F_OPTO": None}, "bandwidth")):
            with self.subTest(part):
                self.assertTrue(any(text in w for w in design(5, 7, **part).warnings))

    def test_poe_power_limit(self):
        self.assertTrue(any("802.3af" in w for w in design(5, 12).warnings))

    def test_impossible_requirements(self):
        for v_out, changes in ((1.8, {}), (5, {"V_IN_MIN": 0.5}), (5, {"V_IN_MAX": 12}), (5, {"D_MAX": 0.8}),
                               (-5, {}), (5, {"R_CS": 0})):
            with self.subTest(v_out=v_out, **changes), self.assertRaises(ValueError):
                design(v_out, 7, **changes)


class TestSavedBoard(unittest.TestCase):
    def test_loop_matches_the_earlier_separate_check(self):
        m = board(F_OPTO=None, R_OB=560, C_CTL=15e-9, R_ZCTL=348, R_IZ=18241, C_IZ=7.9320e-9, C_IP=158.64e-12).margins()
        self.assertAlmostEqual(m.crossover, 5479, delta=5)
        self.assertAlmostEqual(m.phase_margin, 50.2, delta=0.1)
        self.assertAlmostEqual(m.gain_margin, 22.7, delta=0.1)

    def test_optocoupler_range_is_usable(self):
        d = board()
        self.assertLess(d.CTR_LOW, 0.91)
        self.assertGreater(d.CTR_HIGH, 1.25)
        self.assertGreaterEqual(min(d.phase_margin(v) for v in d.input_limits()), 50)

    def test_old_led_resistor_is_flagged(self):
        d = board(R_OB=560)
        self.assertAlmostEqual(d.CTR_LOW, 3.3 / 1.82e3 / (0.81 / 560))
        self.assertTrue(any("light load" in w for w in d.warnings))


class TestOptoBandwidth(unittest.TestCase):
    def test_pole(self):
        pole = design(F_OPTO=50e3).opto_pole(2 * np.pi * 50e3)
        self.assertAlmostEqual(abs(pole), 0.5 ** 0.5)
        self.assertAlmostEqual(np.angle(pole, deg=True), -45)

    def test_lower_bandwidth_lowers_phase_margin(self):
        d = board(F_OPTO=None)
        m = d.margins()
        loss = m.phase_margin - d.phase_margin(F_OPTO=50e3)
        self.assertAlmostEqual(loss, np.degrees(np.arctan(m.crossover / 50e3)), delta=0.5)


class TestCommandLine(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_design(self):
        code, out, _ = self.run_cli("--vout", "5", "--pout", "7", "--vin", "21.6-57", "--fix", "R_CS=0R39")
        self.assertEqual(code, 0)
        for text in ("Transformer", "Optocoupler", "390 mΩ", "fixed", "phase margin"):
            self.assertIn(text, out)

    def test_errors(self):
        code, _, err = self.run_cli("--vout", "1.8", "--pout", "3")
        self.assertEqual(code, 1)
        self.assertIn("V_OUT_NOM", err)
        with self.assertRaises(SystemExit):
            self.run_cli("--vout", "5", "--pout", "3", "--fix", "R_XX=1")


if __name__ == "__main__":
    unittest.main()
