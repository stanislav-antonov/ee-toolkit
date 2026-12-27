"""How the PoE converter's stability spreads with real part tolerances.

Run from the repo root:  python3 -m examples.poe_loop_tolerance

The tolerances below are assumptions. Replace them with the datasheet values
of the parts you fit, starting with the optocoupler's bandwidth and CTR.
"""
import copy

from TPS23753_designer import DesignInputs, Designer
from ee.loop import margins
from ee.mc import between, run, tol

TARGET_PM = 50  # degrees
MINIMUM_PM = 45

# Standard values fitted for the calculated 21.1 kΩ, 6.85 nF and 137 pF
FITTED = dict(R_IZ=21e3, C_IZ=6.8e-9, C_IP=150e-12)

# Optocoupler bandwidth: a guess until the part is chosen
F_OPTO_NOMINAL = 50e3
F_OPTO_RANGE = (30e3, 100e3)


def tolerances(d):
    return dict(
        # 1 % resistors
        R_CS=tol(d.R_CS, 0.01), R_FBU=tol(d.R_FBU, 0.01), R_OB=tol(d.R_OB, 0.01),
        R_CTL=tol(d.R_CTL, 0.01), R_ZCTL=tol(d.R_ZCTL, 0.01), R_IZ=tol(FITTED["R_IZ"], 0.01),
        # 10 % ceramics
        C_CTL=tol(d.C_CTL, 0.10), C_IZ=tol(FITTED["C_IZ"], 0.10), C_IP=tol(FITTED["C_IP"], 0.10),
        # Output capacitors: X5R loses capacitance under DC bias; ESR falls when warm
        C_OUT2=between(0.5 * d.C_OUT2, 1.1 * d.C_OUT2),
        C_OUT1=tol(d.C_OUT1, 0.20), C_OUT1_ESR=between(0.4, 1.25),
        # Opto: TI's 80-160 % range times its 0.7 derating
        CTR_2mA=between(0.56, 1.12),
        F_OPTO=between(*F_OPTO_RANGE),
        L_P=tol(d.L_P, 0.10),
    )


def loop_margins(nominal, **parts):
    """Margins of a built board: nominal design with these actual parts."""
    d = copy.copy(nominal)
    vars(d).update(parts)
    d.K_MPS = nominal.K_MPS * nominal.R_CS / d.R_CS
    d.RHPZ = nominal.RHPZ * nominal.L_P / d.L_P
    m = margins(lambda w: -d.fb(w), 100, 1e6, points=1001)
    return {"crossover": m.crossover, "phase margin": m.phase_margin, "gain margin": m.gain_margin}


def analyse(v_in, trials=2000, seed=1):
    nominal = Designer(DesignInputs(V_ADP_MIN=v_in))
    result = run(lambda **parts: loop_margins(nominal, **parts), tolerances(nominal), trials, seed)
    return loop_margins(nominal, F_OPTO=F_OPTO_NOMINAL, **FITTED), result


def main():
    for v_in in (21.6, 44, 57):
        fitted, result = analyse(v_in)
        print(f"\n=== {v_in} V input, full load ===")
        print(f"Nominal parts: {fitted['crossover'] / 1e3:.2f} kHz, {fitted['phase margin']:.1f}° phase margin\n")
        print(result.report({"crossover": "Hz", "phase margin": "°", "gain margin": "dB"}))
        for limit in (TARGET_PM, MINIMUM_PM, 30):
            print(f"Boards below {limit}° phase margin: {result.below('phase margin', limit):.1%}")
        strongest = ", ".join(f"{name} {r:+.2f}" for name, r in result.sensitivity("phase margin")[:4])
        print(f"Strongest influences on phase margin: {strongest}")


if __name__ == "__main__":
    main()
