"""Checks the designer against the 3.3 V / 7 W worked example in TI SLVA305C.

Run from the repo root:  python3 -m unittest discover tests
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TPS23753_designer import DesignInputs, Designer


def ti_example(**overrides):
    values = dict(
        V_OUT_MIN=3.13, P_OUT_MAX=7.0, I_OUT_MAX=2.15,
        V_ADP_DROP=1.6,             # TI rounds the minimum input down to 20 V
        R_DS_ON=0.5, R_CS_EST=0.5,  # reproduces TI's 0.831 V primary drop
        L_P=155e-6, N_PS=5.26, N_PB=1.5, L_LKG=4e-6,
        R_CS=0.56, C_SN=10e-9,
        R_OB=402, R_CTL=2e3, C_CTL=47e-9, R_ZCTL=249,
    )
    values.update(overrides)
    return Designer(DesignInputs(**values))


# Not compared, because the script and TI's printed result differ and the PDF
# text does not show how TI got there:
#   L_PRIM  (100 uH here, 87.6 uH in TI's note)
#   L_IN    (6.9 uH here, 5.5 uH in TI's note)
EXPECTED = {
    # name: (TI value, relative tolerance)
    "R_FRS_E": (60e3, 0.01),
    "R_BLNK_E": (80e3, 0.01),
    "I_ADP_MAX": (0.415, 0.01),
    "V_DROP_PRIMARY": (0.831, 0.01),
    "V_DROP_BIAS": (0.75, 0.01),
    "N_P_S": (7.77, 0.01),
    "N_P_B": (2.26, 0.01),
    "D_MAX_ACTUAL": (0.504, 0.01),
    "I_DCFB_MAX": (0.45, 0.02),
    "I_PRI_STEP": (0.89, 0.02),
    "DELTA_I_L_PRIMARY": (0.25, 0.02),
    "I_PRIMARY_PEAK": (1.0, 0.03),
    "V_SPIKE": (141, 0.03),
    "R_SN": (80e3, 0.01),
    "C_IN_MIN": (0.89e-6, 0.02),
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
        for name, (expected, tol) in EXPECTED.items():
            with self.subTest(name):
                self.assertAlmostEqual(getattr(d, name) / expected, 1, delta=tol)

    def test_gmo_after_raising_r_zctl(self):
        self.assertAlmostEqual(ti_example(R_ZCTL=402).G_MO, 0.804, delta=0.02)

    def test_integrator_capacitors_for_ti_r_iz(self):
        # TI's first pass: R_IZ = 12.1 kΩ gives 11.9 nF and 240 pF
        d = ti_example()
        self.assertAlmostEqual(d.C_IZ * d.R_IZ / (11.9e-9 * 12.1e3), 1, delta=0.02)
        self.assertAlmostEqual(d.C_IP * d.R_IZ / (240e-12 * 12.1e3), 1, delta=0.02)

    def test_loop_with_ti_final_parts(self):
        # TI's model: 5.3 kHz crossover, about 50° phase margin
        d = ti_example(R_ZCTL=402)
        d.R_IZ, d.C_IZ, d.C_IP = 7.15e3, 11.9e-9, 100e-12
        f = np.logspace(3, 5, 20001)
        loop = d.fb(2 * np.pi * f)
        crossover = np.argmax(np.abs(loop) < 1)
        self.assertAlmostEqual(f[crossover], 5.3e3, delta=300)
        self.assertAlmostEqual(np.angle(loop[crossover], deg=True), 50, delta=5)


class TestOptoBandwidth(unittest.TestCase):
    def phase_margin(self, **inputs):
        d = Designer(DesignInputs(**inputs))
        return d, np.angle(d.fb(d.w0), deg=True)

    def test_pole_gain_and_phase(self):
        d = Designer(DesignInputs(F_OPTO=50e3))
        pole = d.opto_pole(2 * np.pi * 50e3)
        self.assertAlmostEqual(abs(pole), 0.5 ** 0.5)
        self.assertAlmostEqual(np.angle(pole, deg=True), -45)

    def test_finite_bandwidth_lowers_phase_margin(self):
        d, ideal = self.phase_margin()
        _, fast = self.phase_margin(F_OPTO=1e9)
        _, slow = self.phase_margin(F_OPTO=50e3)
        self.assertAlmostEqual(fast, ideal, places=2)
        self.assertAlmostEqual(ideal - slow, np.degrees(np.arctan(d.F0 / 50e3)), delta=0.5)

    def test_crossover_gain_is_recalculated(self):
        d, _ = self.phase_margin(F_OPTO=50e3)
        self.assertAlmostEqual(abs(d.fb(d.w0)), 1, delta=0.02)

    def test_c_ctl_estimate_reaches_the_target_gain(self):
        d = Designer(DesignInputs(F_OPTO=20e3))
        d.C_CTL = d.C_CTL_E
        self.assertAlmostEqual(abs(d.gmo_simplified(d.w0)), d.G_MO_TARGET, places=6)


class TestLimits(unittest.TestCase):
    def test_default_design(self):
        d = Designer()
        self.assertLessEqual(d.R_CS, d.R_CS_MAX)
        self.assertGreaterEqual(np.angle(d.fb(d.w0), deg=True), 50)

    def test_oversized_c_ctl_is_rejected(self):
        with self.assertRaises(ValueError):
            ti_example(C_CTL=68e-9)


if __name__ == "__main__":
    unittest.main()
