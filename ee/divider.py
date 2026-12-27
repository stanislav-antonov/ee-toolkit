"""Resistor dividers: regulator feedback (vref) and plain (vin)."""
import itertools
from dataclasses import dataclass

from . import eseries


@dataclass(frozen=True)
class Divider:
    upper: float
    lower: float
    vout: float
    error: float    # relative to the target, nominal parts
    vmin: float     # worst case
    vmax: float
    current: float  # through the divider, nominal


def feedback_vout(upper, lower, vref):
    """Output of a regulator that holds the divider tap at vref."""
    return vref * (1 + upper / lower)


def divider_vout(upper, lower, vin):
    """Unloaded tap voltage of a divider fed from vin."""
    return vin * lower / (upper + lower)


def evaluate(target, upper, lower, vref=None, vin=None, tol=0.01, source_tol=0.0):
    """Nominal and worst-case result for given resistors."""
    output, source = _mode(vref, vin)
    vout = output(upper, lower, source)
    corners = [output(upper * (1 + a * tol), lower * (1 + b * tol), source * (1 + c * source_tol))
               for a, b, c in itertools.product((-1, 1), repeat=3)]
    current = source / lower if vref is not None else source / (upper + lower)
    return Divider(upper, lower, vout, vout / target - 1, min(corners), max(corners), current)


def design(target, vref=None, vin=None, upper=None, lower=None, series="E96",
           tol=0.01, source_tol=0.0, total=(10e3, 100e3), count=5):
    """Best resistor pairs for a target voltage, closest first.

    Give vref for regulator feedback or vin for a plain divider. Fix one
    resistor with upper or lower; otherwise total bounds upper + lower.
    """
    _mode(vref, vin)
    ratio = target / vref - 1 if vref is not None else vin / target - 1
    if target <= 0 or ratio <= 0:
        raise ValueError("target must be above vref" if vref is not None else "target must be below vin")
    if upper and lower:
        candidates = [(upper, lower)]
    elif upper:
        candidates = [(upper, low) for low in eseries.neighbours(upper / ratio, series)]
    elif lower:
        candidates = [(up, lower) for up in eseries.neighbours(lower * ratio, series)]
    else:
        lowers = eseries.values(total[0] / (1 + ratio) / 1.2, total[1] / (1 + ratio) * 1.2, series)
        candidates = [(up, low) for low in lowers for up in eseries.neighbours(low * ratio, series)
                      if total[0] <= up + low <= total[1]]
    results = {evaluate(target, up, low, vref, vin, tol, source_tol) for up, low in candidates}
    return sorted(results, key=lambda d: (round(abs(d.error), 9), d.upper + d.lower))[:count]


def _mode(vref, vin):
    if (vref is None) == (vin is None):
        raise ValueError("give either vref or vin")
    source = vref if vref is not None else vin
    if source <= 0:
        raise ValueError("vref or vin must be positive")
    return (feedback_vout if vref is not None else divider_vout), source
