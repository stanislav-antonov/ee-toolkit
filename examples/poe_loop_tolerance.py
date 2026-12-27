"""How a converter's stability spreads with real part tolerances.

Run from the repo root:  python3 -m examples.poe_loop_tolerance

The optocoupler and ESR limits come from the designer's shopping list. The
other tolerances are typical values for 1 % resistors and 10 % ceramics.
"""
from ee.mc import between, run, tol
from TPS23753_designer import DesignInputs, Designer


def tolerances(d):
    """Spread of every part that affects the loop, within the designer's limits."""
    if d.CTR_HIGH is None:
        raise ValueError("this design has no valid optocoupler range, see its warnings")
    parts = {name: tol(getattr(d, name), 0.01) for name in ("R_CS", "R_FBU", "R_OB", "R_CTL", "R_ZCTL", "R_IZ")}
    parts.update({name: tol(getattr(d, name), 0.10) for name in ("C_CTL", "C_IZ", "C_IP", "L_P")})
    parts.update(
        CTR=between(d.CTR_LOW, d.CTR_HIGH),
        C_OUT1=tol(d.C_OUT1, 0.20),
        C_OUT1_ESR=between(d.C_OUT1_ESR / 5, d.C_OUT1_ESR),
        C_OUT2=between(d.C_OUT2, 1.2 * d.C_OUT2),
    )
    if d.F_OPTO is not None:
        parts["F_OPTO"] = between(d.F_OPTO, 2 * d.F_OPTO)
    return parts


def analyse(d, v_in, trials=2000, seed=1):
    def trial(**parts):
        m = d.margins(v_in, **parts)
        return {"crossover": m.crossover, "phase margin": m.phase_margin, "gain margin": m.gain_margin}
    return run(trial, tolerances(d), trials, seed)


def main():
    d = Designer(DesignInputs(V_OUT_NOM=3.3, P_OUT_MAX=3))
    for v_in in d.input_limits():
        result = analyse(d, v_in)
        print(f"\n=== {d.V_OUT_NOM:g} V, {d.P_OUT_MAX:g} W at {v_in:g} V input, full load ===")
        print(f"Nominal phase margin: {d.phase_margin(v_in):.1f}°\n")
        print(result.report({"crossover": "Hz", "phase margin": "°", "gain margin": "dB"}))
        for limit in (d.PM_TARGET, d.PM_MIN):
            print(f"Boards below {limit:g}° phase margin: {result.below('phase margin', limit):.1%}")
        strongest = ", ".join(f"{name} {r:+.2f}" for name, r in result.sensitivity("phase margin")[:4])
        print(f"Strongest influences on phase margin: {strongest}")


if __name__ == "__main__":
    main()
