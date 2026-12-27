"""Preferred component values: nearest value, and best pair for a target."""
import math

_E24 = (1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
        3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1)

SERIES = {
    "E6": _E24[::4],
    "E12": _E24[::2],
    "E24": _E24,
    "E48": tuple(round(10 ** (i / 48), 2) for i in range(48)),
    "E96": tuple(round(10 ** (i / 96), 2) for i in range(96)),
}


def _scaled(base, decade):
    return float(f"{base}e{decade}")


def values(low, high, series="E96"):
    """All preferred values from low to high, both included."""
    if not 0 < low <= high:
        raise ValueError("need 0 < low <= high")
    decades = range(math.floor(math.log10(low)) - 1, math.floor(math.log10(high)) + 2)
    slack = 1e-9
    return [v for decade in decades for v in (_scaled(b, decade) for b in _series(series))
            if low * (1 - slack) <= v <= high * (1 + slack)]


def neighbours(value, series="E96"):
    """The preferred values just below and just above (equal if value is one)."""
    if not (value > 0 and math.isfinite(value)):
        raise ValueError("value must be positive")
    around = values(value / 10, value * 10, series)
    below = max(v for v in around if v <= value * (1 + 1e-9))
    above = min(v for v in around if v >= value * (1 - 1e-9))
    return below, above


def nearest(value, series="E96"):
    """The preferred value with the smallest relative error."""
    return min(neighbours(value, series), key=lambda v: abs(v - value))


def pairs(target, series="E96", parallel=False, count=3):
    """Best two-part combinations as (a, b, result), closest first.

    Results add for resistors in series and for capacitors in parallel.
    Use parallel=True for resistors in parallel or capacitors in series.
    """
    found = set()
    if parallel:
        for a in values(target, target * 2, series):
            rest = 1 / target - 1 / a
            if rest > 1e-3 / target:
                found.update((a, b, a * b / (a + b)) for b in neighbours(1 / rest, series) if b >= a)
    else:
        for a in values(target / 2, target, series):
            rest = target - a
            if rest > 1e-3 * target:
                found.update((a, b, a + b) for b in neighbours(rest, series) if b <= a)
    return sorted(found, key=lambda p: (abs(p[2] - target), p[0]))[:count]


def _series(name):
    try:
        return SERIES[name.upper()]
    except KeyError:
        raise ValueError(f"unknown series {name!r}, use one of {', '.join(SERIES)}") from None
