"""Monte Carlo tolerance analysis for any formula.

    from ee.mc import between, run, tol
    from ee.rc import solve_rc

    result = run(lambda r, c: {"f": solve_rc(r=r, c=c).f},
                 {"r": tol(10e3, 0.01), "c": tol(4.7e-9, 0.10)})
    print(result.report())
    result.below("f", 3e3)      # fraction of boards under 3 kHz
"""
from dataclasses import dataclass, field

import numpy as np

from .units import fmt


def tol(nominal, tolerance, normal=False):
    """Nominal value with a tolerance as a fraction: tol(10e3, 0.01) is 1 %.

    Uniform over the band by default, which is the cautious choice. With
    normal=True the band is 3 sigma, and nothing falls outside it.
    """
    def draw(rng, count):
        if normal:
            spread = np.clip(rng.normal(0, 1 / 3, count), -1, 1)
        else:
            spread = rng.uniform(-1, 1, count)
        return nominal * (1 + tolerance * spread)
    return draw


def between(low, high):
    """Uniform between two limits, for values such as CTR or ESR."""
    if low > high:
        raise ValueError("low must not be above high")
    return lambda rng, count: rng.uniform(low, high, count)


@dataclass
class Result:
    inputs: dict
    outputs: dict
    errors: list = field(default_factory=list)  # (trial index, message)

    def values(self, name):
        """Outputs of the trials that gave a value."""
        data = self.outputs[name]
        return data[~np.isnan(data)]

    def missing(self, name):
        """Trials that failed or returned None."""
        return int(np.isnan(self.outputs[name]).sum())

    def percentile(self, name, q):
        return float(np.percentile(self.values(name), q))

    def below(self, name, limit):
        """Fraction of the valid trials under the limit."""
        return float(np.mean(self.values(name) < limit))

    def above(self, name, limit):
        return float(np.mean(self.values(name) > limit))

    def worst(self, name, lowest=True):
        """Inputs and output of the most extreme trial."""
        data = self.outputs[name]
        i = int(np.nanargmin(data) if lowest else np.nanargmax(data))
        return {key: float(v[i]) for key, v in self.inputs.items()}, float(data[i])

    def sensitivity(self, name):
        """Rank correlation of each input with the output, strongest first.

        +1 or -1 means that input alone sets the order of the results.
        """
        valid = ~np.isnan(self.outputs[name])
        output = _ranks(self.outputs[name][valid])
        found = []
        for key, data in self.inputs.items():
            data = data[valid]
            if np.ptp(data) and np.ptp(output):
                found.append((key, float(np.corrcoef(_ranks(data), output)[0, 1])))
        return sorted(found, key=lambda item: -abs(item[1]))

    def report(self, units=None):
        """Text table of the spread. units maps output names to unit strings."""
        units = units or {}
        lines = [f"{'':<16}{'min':>12}{'1%':>12}{'median':>12}{'99%':>12}{'max':>12}"]
        for name in self.outputs:
            if not len(self.values(name)):
                lines.append(f"{name:<16}{'no valid results':>24}")
                continue
            cells = [fmt(self.percentile(name, q), units.get(name, "")) for q in (0, 1, 50, 99, 100)]
            note = f"   ({self.missing(name)} missing)" if self.missing(name) else ""
            lines.append(f"{name:<16}" + "".join(f"{c:>12}" for c in cells) + note)
        return "\n".join(lines)


def run(func, inputs, trials=2000, seed=1):
    """Call func(**inputs) once per trial with randomly drawn values.

    Each input is tol(...), between(...) or a plain number. func returns a
    number or a dict of numbers; None counts as missing. A ValueError in func
    is recorded and that trial counts as missing. The fixed seed makes runs
    repeatable; change it to check that a result is stable.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    rng = np.random.default_rng(seed)
    drawn = {name: source(rng, trials) if callable(source) else np.full(trials, float(source))
             for name, source in inputs.items()}
    rows, errors = [], []
    for i in range(trials):
        try:
            row = func(**{name: float(data[i]) for name, data in drawn.items()})
        except ValueError as error:
            errors.append((i, str(error)))
            row = {}
        rows.append(row if isinstance(row, dict) else {"result": row})
    names = list(dict.fromkeys(name for row in rows for name in row))
    if not names:
        raise ValueError(f"every trial failed, first error: {errors[0][1]}")
    outputs = {name: np.array([np.nan if row.get(name) is None else row[name] for row in rows], dtype=float)
               for name in names}
    return Result(drawn, outputs, errors)


def _ranks(data):
    # Ties are rare with continuous inputs, but average them to stay correct
    _, inverse, counts = np.unique(data, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - counts + ends - 1) / 2)[inverse]
