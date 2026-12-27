# https://www.ti.com/lit/an/slva305c/slva305c.pdf?ts=1777622956261

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class DesignInputs:
    """Requirements, assumptions and selected parts. Defaults: 3.3 V / 3 W design."""
    # ---- Output ----
    V_OUT_NOM: float = 3.3
    V_OUT_MIN: float = 3.15
    V_OUT_RIPPLE: float = 0.05  # 50mV ripple
    P_OUT_MAX: float = 3.0
    P_OUT_MIN: float = 0
    I_OUT_MAX: float = 0.91
    I_OUT_MIN: float = 0

    # ---- Input ----
    V_PSE_MAX: float = 57
    V_PSE_MIN: float = 44
    I_PSE_MAX: float = 0.35
    I_PSE_MIN: float = 0
    V_ADP_NOM: float = 24
    V_ADP_MIN: float = 21.6

    # ---- Switching frequency ----
    FREQ_NOM: float = 250e3

    # ---- Efficiency target ----
    N_FB: float = 0.78

    # ---- Duty cycle ----
    D_MAX_DESIGN: float = 0.6

    # ---- Frequency setting resistor ----
    R_FRS: float = 60.4e3

    # ---- Blanking interval setting resistor ----
    BI: float = 2  # 2% 
    R_BLNK: float = 80.6e3

    # ---- Minimum converter input voltage ----
    V_ADP_DROP: float = 0.7

    # ---- Primary voltage drops ----
    R_DS_ON: float = 0.5
    R_CS_EST: float = 1.2  # initial guess, before the part is selected

    # ---- Secondary and bias voltage drops ----
    V_DROP_SECONDARY: float = 0.4
    V_DVC: float = 0.5
    I_VC: float = 0.005
    R_VC: float = 50
    V_BIAS_NOM: float = 12

    # ---- Select the transformer ----
    L_P: float = 310e-6  # Primary inductance
    N_PS: float = 1 / 0.19  # Turns ratio primary to secondary
    N_PB: float = 1 / 0.7  # Turns ratio primary to bias
    L_LKG: float = 4.75e-6  # Leakage inductance

    # ---- Current sense resistor ----
    V_CS_LIM_MIN: float = 0.5  # datasheet VCSMAX minimum
    R_CS: float = 1.0

    # ---- Snubber ----
    C_WDG: float = 200e-12
    V_SPIKE_NEW: float = 25
    C_SN: float = 4.7e-9  # selected snubber capacitance

    # ---- Input filter ----
    V_IN_RIPPLE: float = 1
    C_IN2: float = 1e-6
    ESR_C_IN2: float = 10e-3
    C_IN1: float = 22e-6
    ESR_C_IN1: float = 1.3
    DELTA_I_C_IN1: float = 0.13

    # ---- Output filter ----
    C_OUT2: float = 2 * 47e-6
    C_OUT2_ESR: float = 2e-3
    C_OUT1: float = 47e-6
    C_OUT1_ESR: float = 1.25

    # ---- Shunt regulator ----
    V_REF: float = 1.24

    # ---- Output voltage setpoint resistors ----
    F_IZ: float = 1e3
    C_IZ_E: float = 4.7e-9
    R_FBU: float = 41.2e3
    R_FBL: float = 24.3e3

    # ---- Opto-Isolator ----
    CTR_2mA: float = 0.85  # from datasheet, at 2mA LED current
    V_LED_OPTO: float = 1.1
    I_LED_OPTO: float = 2e-3
    F_OPTO: Optional[float] = None  # bandwidth from datasheet at a load near R_CTL, None leaves it out

    # ---- Opto-Isolator LED Bias Current ----
    R_OB: float = 560

    # ---- Opto-Isolator transistor bias current ----
    V_ZDC_MAX: float = 1.7
    V_CS_MAX: float = 0.55
    V_B: float = 5
    R_CTL: float = 1.82e3

    # ---- Crossover frequency ----
    F0: float = 5.5e3

    # ---- Overall transfer function ----
    K_CTL: float = 2

    # ---- Compensate opto-isolator or inner loop ----
    G_MO_TARGET: float = 0.75  # initial estimate at F0
    C_CTL: float = 15e-9

    # ---- Inner loop control zero resistor ----
    R_ZCTL: float = 750  # raised from R_CTL / 10, see examples/poe_loop_tolerance.py


class Designer:
    def __init__(self, inputs=None):
        vars(self).update(vars(inputs or DesignInputs()))

        # ---- Frequency setting resistor ----
        self.R_FRS_E = 15e9 / self.FREQ_NOM # datasheet: R(kΩ) = 15000 / f(kHz)

        # ---- Blanking interval setting resistor ----
        self.T_BLNK = (self.BI / 100) / self.FREQ_NOM
        self.R_BLNK_E = self.T_BLNK * 1e12 # datasheet: R(kΩ) = t(ns)

        self.j = 1j

        # ---- Maximum adapter input current ----
        self.I_ADP_MAX = self.P_OUT_MAX / (self.V_ADP_MIN * self.N_FB)

        # ---- Minimum converter input voltage ----
        self.V_FLYBACK_MIN = self.V_ADP_MIN - self.V_ADP_DROP

        #
        # ==== Flyback transformer ====
        #

        # ---- Primary voltage drops ----
        self.V_DROP_PRIMARY = 2 * self.I_ADP_MAX * (self.R_DS_ON + self.R_CS_EST)

        # ---- Secondary and bias voltage drops ----
        self.I_SECONDARY = (self.V_FLYBACK_MIN / self.V_OUT_MIN) * 2 * self.I_ADP_MAX
        self.V_DROP_BIAS = self.V_DVC + self.I_VC * self.R_VC

        # ---- Required transformer turns ratios ----
        self.N_P_S = (self.D_MAX_DESIGN / (1 - self.D_MAX_DESIGN)) * ((self.V_FLYBACK_MIN - self.V_DROP_PRIMARY) / (self.V_OUT_NOM + self.V_DROP_SECONDARY))
        self.N_P_B = (self.D_MAX_DESIGN / (1 - self.D_MAX_DESIGN)) * ((self.V_FLYBACK_MIN - self.V_DROP_PRIMARY) / (self.V_DROP_BIAS + self.V_BIAS_NOM))

        # ---- Target peak primary current ----
        self.I_PEAK = 4/3 * ((self.I_OUT_MAX / self.N_P_S) * (1 / (1 - self.D_MAX_DESIGN)))

        # ---- Primary inductance  ----
        self.L_PRIM = (self.D_MAX_DESIGN / self.FREQ_NOM) * ((self.V_FLYBACK_MIN - self.V_DROP_PRIMARY) / (0.5 * self.I_PEAK))

        # ---- Actual duty cycle at vlotage using selected transformer ----
        self.D_MAX_ACTUAL = ((self.V_OUT_NOM + self.V_DROP_SECONDARY) * self.N_PS) / ((self.V_FLYBACK_MIN - self.V_DROP_PRIMARY) + ((self.V_OUT_NOM + self.V_DROP_SECONDARY) * self.N_PS))

        # ---- Primary currents ----
        self.I_DCFB_MAX = self.P_OUT_MAX / (self.V_FLYBACK_MIN * self.N_FB)
        self.I_PRI_STEP = self.I_DCFB_MAX / self.D_MAX_ACTUAL
        self.DELTA_I_L_PRIMARY = ((self.V_FLYBACK_MIN - self.V_DROP_PRIMARY) / self.L_P) * (self.D_MAX_ACTUAL / self.FREQ_NOM)
        self.I_PRIMARY_PEAK = self.I_PRI_STEP + (self.DELTA_I_L_PRIMARY / 2)

        #
        # ==== Power train ====
        #

        # ---- Current sense resistor ----
        self.R_CS_MAX = self.V_CS_LIM_MIN / self.I_PRIMARY_PEAK

        # ---- Snubber ----
        self.V_SPIKE = self.I_PRIMARY_PEAK * np.sqrt(self.L_LKG / self.C_WDG)
        self.C_SN_MIN = ((self.V_SPIKE / self.V_SPIKE_NEW)**2) * self.C_WDG # snubber capacitance
        self.R_SN = 200 / (self.FREQ_NOM * self.C_SN)                   # snubber resistor

        # ---- Input filter ----
        self.C_IN_MIN = ((self.I_PRI_STEP - self.I_DCFB_MAX) * self.D_MAX_ACTUAL) / (self.FREQ_NOM * self.V_IN_RIPPLE)

        self.DELTA_V_C_IN2 = (((self.I_PRI_STEP - self.I_DCFB_MAX) * self.D_MAX_ACTUAL) / (self.FREQ_NOM * self.C_IN2)) + (self.I_PRI_STEP * self.ESR_C_IN2)

        self.DELTA_V_C_IN1 = self.DELTA_I_C_IN1 * self.ESR_C_IN1

        self.L_IN = ((self.DELTA_V_C_IN1 + self.DELTA_V_C_IN2) / (self.I_PRI_STEP - self.I_DCFB_MAX - self.DELTA_I_C_IN1)) * (self.D_MAX_ACTUAL / self.FREQ_NOM)

        # ---- Secondary currents -----
        self.I_SEC_STEP = self.I_OUT_MAX / (1 - self.D_MAX_ACTUAL)
        self.DELTA_I_L_SECONDARY = 2 * ((self.N_PS * self.I_PRIMARY_PEAK) - self.I_SEC_STEP)
        self.I_SECONDARY_PEAK = self.N_PS * self.I_PRIMARY_PEAK

        # ---- Output filter ----
        self.C_OUT_MIN = ((self.I_SEC_STEP - self.I_OUT_MAX) * (1 - self.D_MAX_ACTUAL)) / (self.FREQ_NOM * self.V_OUT_RIPPLE)
        self.DELTA_V_C_OUT2 = (((self.I_SEC_STEP - self.I_OUT_MAX) * (1 - self.D_MAX_ACTUAL)) / (self.FREQ_NOM * self.C_OUT2)) + (self.I_SEC_STEP - self.I_OUT_MAX) * self.C_OUT2_ESR

        #
        # ==== Feedback loop ====
        #

        # ---- Output voltage setpoint resistors ----
        # Choose RFBU based on expected integrator midband gain and zero location. Estimate the integrator zero
        # location to be approximately 1 kHz, integrator zero capacitors are from 1 nF–10 nF, and low integrator
        # gain.
        self.R_IZ_E = 1 / (2 * np.pi * self.F_IZ * self.C_IZ_E)

        self.R_FBU_E = self.R_IZ_E

        self.R_FBL_E = (self.V_REF * self.R_FBU) / (self.V_OUT_NOM - self.V_REF)

        # ---- Opto-Isolator LED Bias Current ----
        self.V_LED_OPTO_K = self.V_REF + 0.15
        self.R_OB_E = (self.V_OUT_NOM - self.V_LED_OPTO - self.V_LED_OPTO_K) / self.I_LED_OPTO

        # ---- Opto-Isolator transistor bias current ----
        self.V_CTL_MAX = self.V_ZDC_MAX + 2 * self.V_CS_MAX
        self.V_CTL_MOM = (self.V_ZDC_MAX + self.V_CTL_MAX) / 2

        self.R_CTL_E = (self.V_B - self.V_ZDC_MAX) / (self.I_LED_OPTO * self.CTR_2mA)

        #
        # ==== Frequency characteristics ====
        #

        # ---- Modulator power stage (MPS) gain and right-half-plane zero (RHPZ) ----
        self.K_MPS = ((1 - self.D_MAX_ACTUAL) * self.N_PS) / self.R_CS
        self.R_LOAD = (self.V_OUT_NOM ** 2) / self.P_OUT_MAX
        self.RHPZ = self.R_LOAD * ( ((self.N_PS * (1 - self.D_MAX_ACTUAL)) ** 2) / (2 * np.pi * self.D_MAX_ACTUAL * self.L_P) )

        #
        # ==== Loop compensation ====
        #

        # ---- Crossover frequency ----
        self.w0 = 2 * np.pi * self.F0

        # ---- Compensate opto-isolator or inner loop ----
        self.C_CTL_E = self.C_ctl(self.w0, self.G_MO_TARGET)
        if self.C_CTL > 47e-9:
            raise ValueError(f"Selected C_CTL {self.fmt(self.C_CTL, 'F')} is above the 47 nF limit")

        # ---- Inner loop control zero resistor ----
        self.R_ZCTL_E = self.R_CTL / 10

        # ----- Outer loop compensation ----
        self.compensate()

    def compensate(self):
        self.G_MO = np.abs(self.gmo(self.w0))
        if self.G_MO >= 1:
            raise ValueError(f"G_MO at F0 is {self.G_MO:.2f}, must be below 1")
        self.R_IZ = self.R_FBU * ((1 / self.G_MO) - 1)
        self.C_IZ = 5 / (2 * np.pi * self.R_IZ * self.F0)
        self.C_IP = 1 / (20 * np.pi * self.R_IZ * self.F0)

    def fmt(self, v, unit=""):
        v_abs = abs(v)

        if v_abs >= 1e9:
            return f"{v/1e9:.3g} G{unit}"
        elif v_abs >= 1e6:
            return f"{v/1e6:.3g} M{unit}"
        elif v_abs >= 1e3:
            return f"{v/1e3:.3g} k{unit}"
        elif v_abs >= 1:
            return f"{v:.3g} {unit}"
        elif v_abs >= 1e-3:
            return f"{v*1e3:.3g} m{unit}"
        elif v_abs >= 1e-6:
            return f"{v*1e6:.3g} µ{unit}"
        elif v_abs >= 1e-9:
            return f"{v*1e9:.3g} n{unit}"
        else:
            return f"{v:.3g} {unit}"
    
    def C_ctl(self, w, gmo_target=0.75):
        x = (self.R_CTL / self.R_OB) * (self.CTR_2mA / self.K_CTL) * (abs(self.mpf(w) * self.opto_pole(w)) / gmo_target)
        
        if x <= 1:
            raise ValueError(
                f"C_CTL not needed: G_MO at F0 is already below target (x = {x:.2f})"
            )

        return np.sqrt(x**2 - 1) / (w * self.R_CTL)

    # =========================
    # MPS current
    # ========================
    def I_mps(self, w):
        w_rhpz = 2 * np.pi * self.RHPZ
        return self.K_MPS * (1 - self.j*w / w_rhpz)

    # ========================
    # Output impedance
    # ========================
    def Z_out(self, w):
        j = self.j

        Zc1 = 1 / (j*w * self.C_OUT1) + self.C_OUT1_ESR
        Zc2 = 1 / (j*w * self.C_OUT2) + self.C_OUT2_ESR
        Zout = 1 / (1/Zc1 + 1/Zc2 + 1/self.R_LOAD)

        return Zout
    
    # =========================
    # MPF transfer function
    # =========================
    def mpf(self, w):
        return self.I_mps(w) * self.Z_out(w)

    # =========================
    # Opto-isolator bandwidth
    # =========================
    def opto_pole(self, w):
        if self.F_OPTO is None:
            return 1
        return 1 / (1 + self.j * w / (2 * np.pi * self.F_OPTO))

    def opto_simplified(self, w):
        return (self.R_CTL / self.R_OB) * self.CTR_2mA * (1 / (1 + self.j * w * self.C_CTL * self.R_CTL)) * (1 / self.K_CTL) * self.opto_pole(w)

    def gmo_simplified(self, w):
        return -self.mpf(w) * self.opto_simplified(w)
    
    def opto(self, w):
        return (self.R_CTL / self.R_OB) * self.CTR_2mA * ((1 + self.j * w * self.R_ZCTL * self.C_CTL) / (1 + self.j * w * self.C_CTL * (self.R_CTL + self.R_ZCTL))) * (1 / self.K_CTL) * self.opto_pole(w)
    
    def gmo(self, w):
        return -self.mpf(w) * self.opto(w)
    
    def integrator_simplified(self, w):
        return 1 / (self.j * w * self.R_FBU * self.C_IZ)
    
    def integrator(self, w):
        return (self.R_IZ / self.R_FBU) * ((1 + (1 / (self.j * w * self.R_IZ * self.C_IZ))) / (1 + self.j * w * self.R_IZ * self.C_IP))

    def fb(self, w):
        return -self.mpf(w) * self.opto(w) * (self.integrator(w) + 1)
    
    def stability_check(self):
        target_phase_margin = 50

        for _ in range(50):
            fb = self.fb(self.w0)

            phase_margin = np.angle(fb, deg=True)
            gain_db = 20 * np.log10(abs(fb))

            print(f"Phase margin: {phase_margin:.2f}°")
            print(f"Loop gain at F0: {gain_db:.2f} dB")
            
            if phase_margin >= target_phase_margin:
                return
            
            self.R_ZCTL *= 1.05
            print(f"→ Increasing R_ZCTL to {self.fmt(self.R_ZCTL, 'Ω')}")
            self.compensate()
            print(f"→ New G_MO at F0: {self.G_MO:.2f}")
            print(f"→ New R_IZ: {self.fmt(self.R_IZ, 'Ω')}")

        raise ValueError(f"Phase margin below {target_phase_margin}° after 50 steps")

    def pretty(self):
        print("\n=== DESIGN SUMMARY ===\n")

        print("---- Output ----")
        print(f"Vout        : {self.fmt(self.V_OUT_NOM, 'V')}")
        print(f"Iout max    : {self.fmt(self.I_OUT_MAX, 'A')}")
        print(f"Pout max    : {self.fmt(self.P_OUT_MAX, 'W')}")
        print(f"Ripple      : {self.fmt(self.V_OUT_RIPPLE, 'V')}")

        print("\n---- Input ----")
        print(f"PSE range      : {self.fmt(self.V_PSE_MIN, 'V')} - {self.fmt(self.V_PSE_MAX, 'V')}")
        print(f"Adapter        : {self.fmt(self.V_ADP_NOM, 'V')} (min {self.fmt(self.V_ADP_MIN, 'V')})")

        print("\n---- Transformer ----")
        print(f"L_primary(est.): {self.fmt(self.L_PRIM, 'H')}")
        print(f"L_primary      : {self.fmt(self.L_P, 'H')}")
        print(f"Np:Ns(est.)    : {self.N_P_S:.2f}")
        print(f"Np:Ns          : {self.N_PS:.2f}")
        print(f"Np:Nbias(est.) : {self.N_P_B:.2f}")
        print(f"Np:Nbias       : {self.N_PB:.2f}")
        print(f"Ipk primary    : {self.fmt(self.I_PRIMARY_PEAK, 'A')}")

        print("\n---- Primary Side ----")
        print(f"Rcs(max)       : {self.fmt(self.R_CS_MAX, 'Ω')}")
        print(f"Rcs            : {self.fmt(self.R_CS, 'Ω')}")
        print(f"Fswitch        : {self.fmt(self.FREQ_NOM, 'Hz')}")
        print(f"Duty max       : {self.D_MAX_ACTUAL*100:.1f} %")

        print("\n---- Timing ----")
        print(f"R_FRS(est.)    : {self.fmt(self.R_FRS_E, 'Ω')}")
        print(f"R_FRS          : {self.fmt(self.R_FRS, 'Ω')}")
        print(f"R_BLNK(est.)   : {self.fmt(self.R_BLNK_E, 'Ω')}")
        print(f"R_BLNK         : {self.fmt(self.R_BLNK, 'Ω')}")

        print("\n---- Snubber ----")
        print(f"Csn(est.)      : {self.fmt(self.C_SN_MIN, 'F')}")
        print(f"Csn            : {self.fmt(self.C_SN, 'F')}")
        print(f"Rsn            : {self.fmt(self.R_SN, 'Ω')}")

        print("\n---- Input Filter ----")
        print(f"Cin min        : {self.fmt(self.C_IN_MIN, 'F')}")
        print(f"Cin1           : {self.fmt(self.C_IN1, 'F')}")
        print(f"Cin2           : {self.fmt(self.C_IN2, 'F')}")
        print(f"Lin            : {self.fmt(self.L_IN, 'H')}")

        print("\n---- Output Filter ----")
        print(f"Cout min       : {self.fmt(self.C_OUT_MIN, 'F')}")
        print(f"Cout1          : {self.fmt(self.C_OUT1, 'F')}")
        print(f"Cout2          : {self.fmt(self.C_OUT2, 'F')}")

        print("\n======================\n")

        print("\n=== FEEDBACK CONTROL ===\n")

        print("---- Shunt regulator ----")
        print(f"Vref            : {self.fmt(self.V_REF, 'V')}")
        
        print("\n---- Voltage setpoint resistors ----")
        print(f"R_FBU(est.)     : {self.fmt(self.R_FBU_E, 'Ω')}")
        print(f"R_FBU           : {self.fmt(self.R_FBU, 'Ω')}")
        
        print(f"R_FBL(est.)     : {self.fmt(self.R_FBL_E, 'Ω')}")
        print(f"R_FBL           : {self.fmt(self.R_FBL, 'Ω')}")

        print("\n---- Opto-Isolator ----")
        print(f"R_OB(est.)      : {self.fmt(self.R_OB_E, 'Ω')}")
        print(f"R_OB            : {self.fmt(self.R_OB, 'Ω')}")
        
        print(f"R_CTL(est.)     : {self.fmt(self.R_CTL_E, 'Ω')}")
        print(f"R_CTL           : {self.fmt(self.R_CTL, 'Ω')}")
        
        print(f"C_CTL(est.)     : {self.fmt(self.C_CTL_E, 'F')}")
        print(f"C_CTL           : {self.fmt(self.C_CTL, 'F')}")
        
        print(f"R_ZCTL(est.)    : {self.fmt(self.R_ZCTL_E, 'Ω')}")
        print(f"R_ZCTL          : {self.fmt(self.R_ZCTL, 'Ω')}")

        f_opto = self.fmt(self.F_OPTO, 'Hz') if self.F_OPTO else "not modelled, real phase margin is lower"
        print(f"F_OPTO          : {f_opto}")

        print("\n---- Loop compensation ----")
        print(f"F0              : {self.fmt(self.F0, 'Hz')}")
        print(f"G_MO            : {self.G_MO:.2f}")
        print(f"R_IZ(est.)      : {self.fmt(self.R_IZ_E, 'Ω')}")
        print(f"R_IZ            : {self.fmt(self.R_IZ, 'Ω')}")
        print(f"C_IZ(est.)      : {self.fmt(self.C_IZ_E, 'F')}")
        print(f"C_IZ            : {self.fmt(self.C_IZ, 'F')}")
        print(f"C_IP            : {self.fmt(self.C_IP, 'F')}")

    def plot_mpf(self, fmin=1e3, fmax=1e6, points=1000):
        import matplotlib.pyplot as plt

        freqs = np.logspace(np.log10(fmin), np.log10(fmax), points)
        w = 2 * np.pi * freqs

        mpf_vals = np.array([self.mpf(wi) for wi in w])

        mag = 20 * np.log10(np.abs(mpf_vals))
        phase = np.angle(mpf_vals, deg=True)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

        # ---- Magnitude ----
        ax1.semilogx(freqs, mag)
        ax1.set_ylabel("MPF Gain (dB)")
        ax1.grid(True)

        # ---- Phase ----
        ax2.semilogx(freqs, phase)
        ax2.set_ylabel("Phase (deg)")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.grid(True)

        plt.suptitle("Modulator Power Stage (MPF) Bode Plot")
        plt.show()


def main():
    designer = Designer()
    designer.pretty()
    #designer.plot_mpf()
    designer.stability_check()


if __name__ == "__main__":
    main()
