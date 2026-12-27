"""Flyback converter designer for the TI TPS23753 PoE controller.

Give the requirements; every part is calculated and rounded to a preferred
value. Fix any part you already have, and the rest is worked out around it:

    python3 TPS23753_designer.py --vout 5 --pout 7 --vin 21.6-57
    python3 TPS23753_designer.py --vout 5 --pout 7 --fix R_CS=0.39 --fix L_P=150u

Method: https://www.ti.com/lit/an/slva305c/slva305c.pdf
"""
import argparse
import copy
import sys
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

from ee import divider, eseries
from ee.loop import margins, plot_bode
from ee.units import fmt, parse

# Controller limits from the datasheet
V_CS_LIMIT_MIN = 0.5      # current limit threshold, lowest
V_CS_LIMIT_MAX = 0.6      # and highest
V_SLOPE_MIN = 0.09        # internal slope compensation at maximum duty
DUTY_LIMIT_MIN = 0.76     # maximum duty cycle, lowest
DUTY_LIMIT_MAX = 0.81     # and highest
C_CTL_LIMIT = 47e-9

POE_POWER = 12.95         # input power for an IEEE 802.3af device
TLV431_MAX = 6.0          # cathode voltage
MOSFET_RATINGS = (60, 80, 100, 150, 200, 250, 300, 400, 500, 600, 650, 800)
RECTIFIER_RATINGS = (20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 600)


@dataclass
class DesignInputs:
    """Requirements first, then assumptions, then parts. A part left as None is chosen."""
    # ---- Requirements ----
    V_OUT_NOM: float
    P_OUT_MAX: float
    I_OUT_MAX: Optional[float] = None  # P_OUT_MAX / V_OUT_NOM
    V_IN_MIN: float = 21.6             # 24 V adapter - 10 %
    V_IN_MAX: float = 57               # PoE maximum
    FREQ_NOM: float = 250e3
    V_OUT_RIPPLE: float = 50e-3
    V_IN_RIPPLE: float = 1
    PM_TARGET: float = 50              # nominal phase margin, degrees
    PM_MIN: float = 45                 # over the allowed spread of parts
    GM_MIN: float = 10                 # nominal gain margin, dB

    # ---- Assumptions ----
    EFFICIENCY: float = 0.78
    D_MAX: float = 0.5                 # duty cycle aimed for at V_IN_MIN
    RIPPLE_RATIO: float = 0.3          # inductor ripple / primary step current
    BI: float = 2                      # blanking interval, % of the period
    V_IN_DROP: float = 0.7             # input diode
    R_DS_ON: float = 0.5
    R_CS_EST: Optional[float] = None   # first guess, for the primary voltage drop
    V_DROP_SECONDARY: float = 0.4
    V_BIAS_NOM: float = 12
    V_DVC: float = 0.5
    I_VC: float = 5e-3
    R_VC: float = 50
    C_WDG: float = 200e-12             # winding and MOSFET capacitance
    V_SPIKE_NEW: float = 25            # leakage spike left by the snubber

    # ---- Transformer ----
    N_PS: Optional[float] = None       # turns ratio primary to secondary
    N_PB: Optional[float] = None       # turns ratio primary to bias
    L_P: Optional[float] = None
    L_LKG: Optional[float] = None      # 2.5 % of L_P

    # ---- Primary side ----
    R_FRS: Optional[float] = None
    R_BLNK: Optional[float] = None
    R_CS: Optional[float] = None
    C_SN: Optional[float] = None
    R_SN: Optional[float] = None

    # ---- Input filter ----
    C_IN1: float = 22e-6               # electrolytic
    ESR_C_IN1: float = 1.3
    DELTA_I_C_IN1: float = 0.13        # its ripple current rating
    C_IN2: Optional[float] = None      # ceramic
    ESR_C_IN2: float = 10e-3
    L_IN: Optional[float] = None

    # ---- Output filter ----
    C_OUT2: Optional[float] = None     # ceramic, effective value at V_OUT_NOM
    C_OUT2_ESR: float = 2e-3
    C_OUT1: float = 47e-6              # electrolytic, damps the loop
    C_OUT1_ESR: float = 1.25           # highest value, including cold

    # ---- Feedback ----
    V_REF: float = 1.24                # TLV431
    R_FBU: Optional[float] = None
    R_FBL: Optional[float] = None
    CTR: float = 0.85                  # lowest optocoupler CTR at I_LED_OPTO
    F_OPTO: Optional[float] = 50e3     # lowest optocoupler bandwidth, None ignores it
    V_LED_OPTO: float = 1.1
    I_LED_OPTO: Optional[float] = None # 2 mA, less with a high CTR
    R_OB: Optional[float] = None
    V_B: float = 5
    V_ZDC_MAX: float = 1.7
    R_CTL: Optional[float] = None

    # ---- Loop compensation ----
    F0: Optional[float] = None
    K_CTL: float = 2
    G_MO_TARGET: float = 0.75
    C_CTL: Optional[float] = None
    R_ZCTL: Optional[float] = None
    R_IZ: Optional[float] = None
    C_IZ: Optional[float] = None
    C_IP: Optional[float] = None


class Designer:
    """Attributes ending in _E are calculated; the plain name is the part used."""

    def __init__(self, inputs):
        vars(self).update(vars(inputs))
        self.j = 1j
        self.fixed = {f.name for f in fields(inputs)
                      if f.default is None and getattr(inputs, f.name) is not None}
        self.check_inputs()
        if self.I_OUT_MAX is None:
            self.I_OUT_MAX = self.P_OUT_MAX / self.V_OUT_NOM
        self.R_LOAD = self.V_OUT_NOM ** 2 / self.P_OUT_MAX

        self.design_timing()
        self.design_transformer()
        self.design_primary()
        self.design_input_filter()
        self.design_output_filter()
        self.design_feedback()
        self.design_compensation()
        self.find_opto_limits()
        self.warnings = self.find_warnings()

    def check_inputs(self):
        for f in fields(DesignInputs):
            value = getattr(self, f.name)
            if value is not None and not value > 0:
                raise ValueError(f"{f.name} must be positive")
        if self.V_IN_MIN - self.V_IN_DROP <= 0 or self.V_IN_MAX < self.V_IN_MIN:
            raise ValueError("input range must be low-high and above the input diode drop")
        if not self.D_MAX < DUTY_LIMIT_MIN:
            raise ValueError(f"D_MAX must be below the controller's {DUTY_LIMIT_MIN:.0%} limit")
        lowest = self.V_LED_OPTO + self.V_REF + 0.15
        if self.V_OUT_NOM < lowest + 0.3:
            raise ValueError(f"V_OUT_NOM must be at least {lowest + 0.3:.1f} V to drive the "
                             f"optocoupler LED and shunt regulator")

    def select(self, name, value, series="E96", rounding="nearest"):
        """Store the calculated value, and use a preferred one unless it is fixed."""
        setattr(self, name + "_E", value)
        if getattr(self, name) is None:
            below, above = eseries.neighbours(value, series)
            chosen = {"nearest": eseries.nearest(value, series), "down": below, "up": above}
            setattr(self, name, chosen[rounding])

    # =========================
    # Power stage
    # =========================
    def design_timing(self):
        self.select("R_FRS", 15e9 / self.FREQ_NOM)  # datasheet: R(kΩ) = 15000 / f(kHz)
        self.T_BLNK = (self.BI / 100) / self.FREQ_NOM
        self.select("R_BLNK", self.T_BLNK * 1e12)   # datasheet: R(kΩ) = t(ns)

    def set_input(self, v_in):
        """Duty cycle and power stage gain at one input voltage, full load."""
        self.V_IN = v_in
        self.V_FLYBACK = v_in - self.V_IN_DROP
        self.I_IN = self.P_OUT_MAX / (v_in * self.EFFICIENCY)
        self.V_DROP_PRIMARY = 2 * self.I_IN * (self.R_DS_ON + self.R_CS_EST)
        self.V_PRIMARY = self.V_FLYBACK - self.V_DROP_PRIMARY
        if self.V_PRIMARY <= 0:
            raise ValueError("primary voltage drop is larger than the input, use lower R_DS_ON")
        if self.N_PS is not None:
            self.V_REFLECTED = (self.V_OUT_NOM + self.V_DROP_SECONDARY) * self.N_PS
            self.D = self.V_REFLECTED / (self.V_PRIMARY + self.V_REFLECTED)
        if None not in (self.N_PS, self.L_P, self.R_CS):
            self.K_MPS = (1 - self.D) * self.N_PS / self.R_CS
            self.RHPZ = self.R_LOAD * (self.N_PS * (1 - self.D)) ** 2 / (2 * np.pi * self.D * self.L_P)

    def at(self, v_in, **parts):
        """This built board at another input voltage, or with other actual parts."""
        d = copy.copy(self)
        vars(d).update(parts)
        d.set_input(v_in)
        return d

    def design_transformer(self):
        if self.R_CS_EST is None:
            # Aim for the lowest current limit at about 1.2 x twice the input current
            self.R_CS_EST = V_CS_LIMIT_MIN / (2.4 * self.P_OUT_MAX / (self.V_IN_MIN * self.EFFICIENCY))
        self.set_input(self.V_IN_MIN)

        # ---- Turns ratios ----
        duty_ratio = self.D_MAX / (1 - self.D_MAX)
        self.V_DROP_BIAS = self.V_DVC + self.I_VC * self.R_VC
        self.N_PS_E = duty_ratio * self.V_PRIMARY / (self.V_OUT_NOM + self.V_DROP_SECONDARY)
        if self.N_PS is None:
            self.N_PS = float(f"{self.N_PS_E:.2g}")
        self.set_input(self.V_IN_MIN)
        self.N_PB_E = self.V_REFLECTED / (self.V_BIAS_NOM + self.V_DROP_BIAS)
        if self.N_PB is None:
            self.N_PB = float(f"{self.N_PB_E:.2g}")

        # ---- Primary inductance and currents ----
        self.I_DCFB_MAX = self.P_OUT_MAX / (self.V_FLYBACK * self.EFFICIENCY)
        self.I_PRI_STEP = self.I_DCFB_MAX / self.D
        volt_seconds = self.V_PRIMARY * self.D / self.FREQ_NOM
        self.select("L_P", volt_seconds / (self.RIPPLE_RATIO * self.I_PRI_STEP), "E24")
        if self.L_LKG is None:
            self.L_LKG = 0.025 * self.L_P
        self.DELTA_I_L_PRIMARY = volt_seconds / self.L_P
        self.I_PRIMARY_PEAK = self.I_PRI_STEP + self.DELTA_I_L_PRIMARY / 2

        # ---- Secondary currents ----
        self.I_SEC_STEP = self.I_OUT_MAX / (1 - self.D)
        self.I_SECONDARY_PEAK = self.N_PS * self.I_PRIMARY_PEAK
        self.DELTA_I_L_SECONDARY = 2 * (self.I_SECONDARY_PEAK - self.I_SEC_STEP)

    def design_primary(self):
        # ---- Current sense resistor, 10 % below the limit ----
        self.R_CS_MAX = V_CS_LIMIT_MIN / self.I_PRIMARY_PEAK
        self.select("R_CS", 0.9 * self.R_CS_MAX, "E24", "down")
        self.set_input(self.V_IN_MIN)
        self.I_LIMIT_MAX = V_CS_LIMIT_MAX / self.R_CS

        # ---- Snubber ----
        self.V_SPIKE = self.I_PRIMARY_PEAK * np.sqrt(self.L_LKG / self.C_WDG)
        self.select("C_SN", (self.V_SPIKE / self.V_SPIKE_NEW) ** 2 * self.C_WDG, "E12", "up")
        self.select("R_SN", 200 / (self.FREQ_NOM * self.C_SN), "E24")

        # ---- Voltage stress at the highest input ----
        self.V_DS_MAX = self.V_IN_MAX + self.V_REFLECTED + self.V_SPIKE_NEW
        self.V_RECTIFIER = self.V_OUT_NOM + self.V_IN_MAX / self.N_PS

    def design_input_filter(self):
        ripple_current = self.I_PRI_STEP - self.I_DCFB_MAX
        on_time = self.D / self.FREQ_NOM
        self.select("C_IN2", ripple_current * on_time / self.V_IN_RIPPLE, "E6", "up")
        self.DELTA_V_C_IN2 = ripple_current * on_time / self.C_IN2 + self.I_PRI_STEP * self.ESR_C_IN2
        self.DELTA_V_C_IN1 = self.DELTA_I_C_IN1 * self.ESR_C_IN1
        # The electrolytic can take all the ripple of a small converter
        excess = ripple_current - self.DELTA_I_C_IN1
        self.L_IN_E = None
        if excess > 0:
            self.select("L_IN", (self.DELTA_V_C_IN1 + self.DELTA_V_C_IN2) / excess * on_time, "E12", "up")

    def design_output_filter(self):
        ripple_current = self.I_SEC_STEP - self.I_OUT_MAX
        charge = ripple_current * (1 - self.D) / self.FREQ_NOM
        self.C_OUT_MIN = charge / self.V_OUT_RIPPLE
        self.select("C_OUT2", self.C_OUT_MIN / 0.9, "E6", "up")  # leave 10 % of the ripple for ESR
        self.C_OUT2_ESR_MAX = (self.V_OUT_RIPPLE - charge / self.C_OUT2) / ripple_current
        self.DELTA_V_OUT = charge / self.C_OUT2 + ripple_current * self.C_OUT2_ESR

    # =========================
    # Feedback
    # =========================
    def design_feedback(self):
        # ---- Output voltage setpoint, upper resistor 30 k to 50 k ----
        ratio = self.V_OUT_NOM / self.V_REF - 1
        if self.R_FBU is None and self.R_FBL is None:
            options = [divider.design(self.V_OUT_NOM, vref=self.V_REF, upper=u, count=1)[0]
                       for u in eseries.values(30e3, 50e3)]
            best = min(options, key=lambda d: abs(d.error))
            self.R_FBU, self.R_FBL = best.upper, best.lower
        self.select("R_FBU", (self.R_FBL or 0) * ratio or self.R_FBU)
        self.select("R_FBL", self.R_FBU / ratio)
        self.V_OUT_SET = divider.feedback_vout(self.R_FBU, self.R_FBL, self.V_REF)

        # ---- Optocoupler LED and transistor bias ----
        self.V_LED_OPTO_K = self.V_REF + 0.15
        if self.I_LED_OPTO is None:
            # Keeps R_CTL near 2 kΩ, so that C_CTL stays below its limit
            self.I_LED_OPTO = min(2e-3, (self.V_B - self.V_ZDC_MAX) / (1.95e3 * self.CTR))
        led_voltage = self.V_OUT_NOM - self.V_LED_OPTO - self.V_LED_OPTO_K
        self.select("R_OB", led_voltage / self.I_LED_OPTO, rounding="down")
        self.I_LED_MAX = led_voltage / self.R_OB
        self.select("R_CTL", (self.V_B - self.V_ZDC_MAX) / (self.I_LED_MAX * self.CTR), rounding="up")

    def design_compensation(self):
        """Highest crossover that meets the phase margins at both input limits."""
        if self.R_ZCTL is not None:
            zeros = [self.R_ZCTL]
        else:
            zeros = eseries.values(self.R_CTL * 0.1, self.R_CTL * 0.6, "E24")

        # TI keeps G_MO at 0.5 to 0.8 and F0 near a quarter of the right-half-plane
        # zero. Go beyond that only when nothing fits.
        best = best_score = None
        for gmo_limit, fraction in ((0.85, 1 / 4), (0.95, 1 / 4), (0.95, 1 / 3)):
            for f0 in [self.F0] if self.F0 else self.RHPZ * fraction * np.arange(1, 0.29, -0.05):
                trials = [t for t in (self.try_compensation(f0, rz, gmo_limit) for rz in zeros) if t]
                for t in trials:
                    nominal = min(t.phase_margin(v) for v in t.input_limits())
                    gain = min(t.gain_margin(v) for v in t.input_limits())
                    spread = min(t.worst_phase_margin(k * t.CTR) for k in (1, 1.5)) - 2
                    score = min(nominal - self.PM_TARGET, spread - self.PM_MIN, gain - self.GM_MIN)
                    if best is None or score > best_score:
                        best, best_score = t, score
                if best is not None and best_score >= 0:
                    vars(self).update(vars(best))
                    return
        if best is None:
            raise ValueError("no compensation found: the loop gain is too high, "
                             "try a higher F0 or R_OB, or a lower CTR")
        vars(self).update(vars(best))

    def try_compensation(self, f0, r_zctl, gmo_limit):
        t = copy.copy(self)
        t.F0, t.R_ZCTL = f0, r_zctl
        t.w0 = 2 * np.pi * f0
        t.C_CTL_E = t.C_ctl(t.w0, t.G_MO_TARGET)
        if t.C_CTL is None:
            t.C_CTL = min(max(eseries.nearest(t.C_CTL_E or 1e-9, "E12"), 1e-9), C_CTL_LIMIT)
        t.G_MO = abs(t.gmo(t.w0))
        if t.R_IZ is None and t.G_MO > gmo_limit:
            return None
        t.select("R_IZ", max(t.R_FBU * (1 / t.G_MO - 1), 1.0))
        t.select("C_IZ", 5 / (2 * np.pi * t.R_IZ * f0), "E12")
        t.select("C_IP", 1 / (20 * np.pi * t.R_IZ * f0), "E12")
        return t

    def C_ctl(self, w, gmo_target):
        """Capacitor that brings G_MO down to the target, 0 if it already is."""
        x = (self.R_CTL / self.R_OB) * (self.CTR / self.K_CTL) * (abs(self.mpf(w) * self.opto_pole(w)) / gmo_target)
        return np.sqrt(x**2 - 1) / (w * self.R_CTL) if x > 1 else 0.0

    # =========================
    # Transfer functions
    # =========================
    def I_mps(self, w):
        return self.K_MPS * (1 - self.j * w / (2 * np.pi * self.RHPZ))

    def Z_out(self, w):
        Zc1 = 1 / (self.j * w * self.C_OUT1) + self.C_OUT1_ESR
        Zc2 = 1 / (self.j * w * self.C_OUT2) + self.C_OUT2_ESR
        return 1 / (1 / Zc1 + 1 / Zc2 + 1 / self.R_LOAD)

    def mpf(self, w):
        return self.I_mps(w) * self.Z_out(w)

    def opto_pole(self, w):
        if self.F_OPTO is None:
            return 1
        return 1 / (1 + self.j * w / (2 * np.pi * self.F_OPTO))

    def opto(self, w):
        lag = (1 + self.j * w * self.R_ZCTL * self.C_CTL) / (1 + self.j * w * self.C_CTL * (self.R_CTL + self.R_ZCTL))
        return (self.R_CTL / self.R_OB) * self.CTR * lag / self.K_CTL * self.opto_pole(w)

    def gmo(self, w):
        return -self.mpf(w) * self.opto(w)

    def integrator(self, w):
        return (self.R_IZ / self.R_FBU) * ((1 + (1 / (self.j * w * self.R_IZ * self.C_IZ))) / (1 + self.j * w * self.R_IZ * self.C_IP))

    def fb(self, w):
        return self.gmo(w) * (self.integrator(w) + 1)

    # =========================
    # Stability
    # =========================
    def input_limits(self):
        return sorted({self.V_IN_MIN, self.V_IN_MAX})

    def margins(self, v_in=None, **parts):
        d = self.at(v_in or self.V_IN_MIN, **parts)
        return margins(lambda w: -d.fb(w), 10, 1e6, points=401)

    def phase_margin(self, v_in=None, **parts):
        result = self.margins(v_in, **parts).phase_margin
        return -180.0 if result is None else result

    def gain_margin(self, v_in=None, **parts):
        result = self.margins(v_in, **parts).gain_margin
        return float("inf") if result is None else result

    def worst_phase_margin(self, ctr):
        """Lowest over the input range and the allowed C_OUT1 ESR."""
        return min(self.phase_margin(v, CTR=ctr, C_OUT1_ESR=esr)
                   for v in self.input_limits() for esr in (self.C_OUT1_ESR / 5, self.C_OUT1_ESR))

    def find_opto_limits(self):
        # Lowest: must pull CTL down to zero duty with the LED current available
        self.CTR_LOW = (self.V_B - self.V_ZDC_MAX) / (self.R_CTL * self.I_LED_MAX)
        # Highest: phase margin stays above PM_MIN, with 2° kept for the other parts
        self.CTR_HIGH = None
        for ctr in np.geomspace(self.CTR_LOW, 10 * self.CTR_LOW, 60):
            if self.worst_phase_margin(ctr) < self.PM_MIN + 2:
                break
            self.CTR_HIGH = float(ctr)

    def find_warnings(self):
        found = []

        def warn(problem, text):
            if problem:
                found.append(text)

        warn(self.R_CS > self.R_CS_MAX, f"R_CS {fmt(self.R_CS, 'Ω')} can limit the current before full load, "
             f"maximum is {fmt(self.R_CS_MAX, 'Ω')}")
        warn(self.D > DUTY_LIMIT_MIN, f"duty cycle {self.D:.0%} is above the controller's {DUTY_LIMIT_MIN:.0%} limit")
        slope = V_SLOPE_MIN / (DUTY_LIMIT_MAX / self.FREQ_NOM)
        needed = (self.V_REFLECTED - self.V_PRIMARY) / self.L_P * self.R_CS / 2
        warn(needed > slope, "duty cycle is above 50 % and the internal slope compensation is too small, "
             "lower D_MAX or N_PS")
        warn(self.P_OUT_MAX / self.EFFICIENCY > POE_POWER, f"input power {self.P_OUT_MAX / self.EFFICIENCY:.1f} W "
             f"is above the {POE_POWER} W PoE limit (802.3af)")
        warn(self.C_SN < 0.99 * self.C_SN_E, f"C_SN is below the calculated {fmt(self.C_SN_E, 'F')}")
        warn(self.C_IN2 < 0.99 * self.C_IN2_E, f"C_IN2 is below the calculated {fmt(self.C_IN2_E, 'F')}")
        warn(self.DELTA_V_OUT > 1.01 * self.V_OUT_RIPPLE, f"output ripple {fmt(self.DELTA_V_OUT, 'V')} is above "
             f"the {fmt(self.V_OUT_RIPPLE, 'V')} target")
        warn(abs(self.V_OUT_SET / self.V_OUT_NOM - 1) > 0.01, f"feedback resistors set {fmt(self.V_OUT_SET, 'V', 4)}, "
             f"{self.V_OUT_SET / self.V_OUT_NOM - 1:+.1%} from the target")
        warn(self.V_OUT_NOM - self.V_LED_OPTO > TLV431_MAX, "the output is too high for a TLV431 cathode (6 V), "
             "use a shunt regulator with the same reference and a higher rating")
        warn(self.C_CTL > C_CTL_LIMIT * 1.001, f"C_CTL {fmt(self.C_CTL, 'F')} is above the {fmt(C_CTL_LIMIT, 'F')} limit")
        for v in self.input_limits():
            pm = self.phase_margin(v)
            warn(pm < self.PM_TARGET, f"phase margin at {v:g} V input is {pm:.1f}°, target is {self.PM_TARGET:g}°")
            gm = self.gain_margin(v)
            warn(gm < self.GM_MIN, f"gain margin at {v:g} V input is {gm:.1f} dB, minimum is {self.GM_MIN:g} dB")
        warn(self.F_OPTO is None, "optocoupler bandwidth is not modelled, real phase margin is lower")
        warn(self.CTR_LOW > 1.02 * self.CTR, f"at light load the optocoupler needs a CTR of {self.CTR_LOW:.0%}, "
             f"above the {self.CTR:.0%} assumed: lower R_OB or raise R_CTL")
        warn(self.CTR_HIGH is None, f"no optocoupler CTR keeps the phase margin above {self.PM_MIN:g}°")
        return found

    # =========================
    # Output
    # =========================
    def pretty(self):
        def row(label, text):
            print(f"  {label:<11}: {text}")

        def part(name, unit):
            calculated = getattr(self, name + "_E", None)
            used = fmt(getattr(self, name), unit)
            note = "fixed" if name in self.fixed else ""
            print(f"  {name:<11}: {used:<10}  {fmt(calculated, unit) if calculated else '-':<10}  {note}".rstrip())

        def rating(voltage, ratings, headroom):
            needed = headroom * voltage
            return next((f"{r} V" for r in ratings if r >= needed), f"above {needed:.0f} V")

        print(f"\n=== {self.V_OUT_NOM:g} V, {fmt(self.P_OUT_MAX, 'W')} from {self.V_IN_MIN:g}-{self.V_IN_MAX:g} V ===")

        print("\nWhat to buy")
        row("Transformer", f"{fmt(self.L_P, 'H')} primary, turns {self.N_PS:.3g}:1 to output, {self.N_PB:.3g}:1 to bias, "
            f"saturation above {fmt(self.I_LIMIT_MAX, 'A')}, leakage below {fmt(self.L_LKG, 'H')}")
        row("MOSFET", f"{rating(self.V_DS_MAX, MOSFET_RATINGS, 1.2)} (sees {self.V_DS_MAX:.0f} V), "
            f"below {fmt(self.R_DS_ON, 'Ω')}")
        row("Rectifier", f"{rating(self.V_RECTIFIER, RECTIFIER_RATINGS, 1.5)} (sees {self.V_RECTIFIER:.0f} V), "
            f"{fmt(self.I_SECONDARY_PEAK, 'A')} peak, {fmt(self.I_OUT_MAX, 'A')} average")
        if self.CTR_HIGH is None:
            row("Optocoupler", "none fits, see the warnings")
        else:
            bandwidth = f", bandwidth at least {fmt(self.F_OPTO, 'Hz')} with a {fmt(self.R_CTL, 'Ω')} load" if self.F_OPTO else ""
            row("Optocoupler", f"CTR {self.CTR_LOW:.0%} to {self.CTR_HIGH:.0%} at {fmt(self.I_LED_MAX, 'A')}, "
                f"over temperature and age{bandwidth}")
        row("C_OUT1", f"{fmt(self.C_OUT1, 'F')} electrolytic, ESR {fmt(self.C_OUT1_ESR / 5, 'Ω')} to "
            f"{fmt(self.C_OUT1_ESR, 'Ω')} including cold")
        row("C_OUT2", f"{fmt(self.C_OUT2, 'F')} ceramic, effective at {self.V_OUT_NOM:g} V, "
            f"ESR below {fmt(max(self.C_OUT2_ESR_MAX, 0), 'Ω', 2)}")
        row("C_IN1", f"{fmt(self.C_IN1, 'F')} electrolytic, above {1.2 * self.V_IN_MAX:.0f} V, "
            f"{fmt(self.DELTA_I_C_IN1, 'A')} ripple rating")

        print(f"\n  {'Part':<11}: {'Use':<10}  Calculated")
        for name, unit in (("R_FRS", "Ω"), ("R_BLNK", "Ω"), ("R_CS", "Ω"), ("C_SN", "F"), ("R_SN", "Ω"),
                           ("C_IN2", "F"), ("L_IN", "H"), ("C_OUT2", "F"), ("R_FBU", "Ω"), ("R_FBL", "Ω"),
                           ("R_OB", "Ω"), ("R_CTL", "Ω"), ("C_CTL", "F"), ("R_ZCTL", "Ω"), ("R_IZ", "Ω"),
                           ("C_IZ", "F"), ("C_IP", "F")):
            if getattr(self, name) is None:
                row(name, "not needed")
            else:
                part(name, unit)

        print("\nOperating point")
        row("Duty cycle", f"{self.D:.1%} at {self.V_IN_MIN:g} V")
        row("Primary", f"{fmt(self.I_PRIMARY_PEAK, 'A')} peak")
        row("Output", f"{fmt(self.V_OUT_SET, 'V', 4)}, {fmt(self.DELTA_V_OUT, 'V')} ripple")

        print("\nStability at full load")
        for v in self.input_limits():
            m = self.margins(v)
            if m.crossover is None:
                row(f"{v:g} V", "no crossover")
                continue
            gain = f", {m.gain_margin:.1f} dB gain margin" if m.gain_margin is not None else ""
            row(f"{v:g} V", f"{fmt(m.crossover, 'Hz')} crossover, {m.phase_margin:.1f}° phase margin{gain}")

        if self.warnings:
            print("\nWarnings")
            for text in self.warnings:
                print(f"  ! {text}")
        print()

    def plot(self, v_in=None, path=None):
        v = v_in or self.V_IN_MIN
        d = self.at(v)
        plot_bode(lambda w: -d.fb(w), 10, 1e6, title=f"Loop gain at {v:g} V input", path=path)


def _value(text):
    try:
        return parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _range(text):
    low, _, high = text.partition("-")
    return _value(low), _value(high or low)


def _fix(text):
    name, _, value = text.partition("=")
    if name not in {f.name for f in fields(DesignInputs)} or not value:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=VALUE with a name from DesignInputs")
    return name, _value(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description="TPS23753 flyback converter designer")
    parser.add_argument("--vout", type=_value, required=True, help="output voltage")
    parser.add_argument("--pout", type=_value, required=True, help="output power in W")
    parser.add_argument("--vin", type=_range, default=(21.6, 57.0), help="input range, default 21.6-57")
    parser.add_argument("--freq", type=_value, default=250e3, help="switching frequency, default 250k")
    parser.add_argument("--ripple", type=_value, default=50e-3, help="output ripple, default 50m")
    parser.add_argument("--pm", type=_value, default=50, help="phase margin target in degrees, default 50")
    parser.add_argument("--ctr", type=_value, default=0.85, help="lowest optocoupler CTR, default 0.85")
    parser.add_argument("--opto-bw", type=_value, default=50e3, help="lowest optocoupler bandwidth, default 50k")
    parser.add_argument("--fix", type=_fix, action="append", default=[], metavar="NAME=VALUE",
                        help="use this part or assumption, e.g. R_CS=0.39 (repeatable)")
    parser.add_argument("--plot", action="store_true", help="show the Bode plot")
    args = parser.parse_args(argv)
    values = dict(V_OUT_NOM=args.vout, P_OUT_MAX=args.pout, V_IN_MIN=args.vin[0], V_IN_MAX=args.vin[1],
                  FREQ_NOM=args.freq, V_OUT_RIPPLE=args.ripple, PM_TARGET=args.pm, CTR=args.ctr, F_OPTO=args.opto_bw)
    values.update(args.fix)
    try:
        designer = Designer(DesignInputs(**values))
    except ValueError as error:
        print(f"Cannot design this converter: {error}", file=sys.stderr)
        return 1
    designer.pretty()
    if args.plot:
        designer.plot()
    return 0


if __name__ == "__main__":
    sys.exit(main())
