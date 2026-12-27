"""RC and LC: give two values, get the third."""
import math
from collections import namedtuple

RC = namedtuple("RC", "r c f tau")
LC = namedtuple("LC", "l c f z0")


def solve_rc(r=None, c=None, f=None):
    """First-order RC: f is the -3 dB cutoff, tau the time constant."""
    _check(r=r, c=c, f=f)
    if f is None:
        f = 1 / (2 * math.pi * r * c)
    elif r is None:
        r = 1 / (2 * math.pi * f * c)
    else:
        c = 1 / (2 * math.pi * f * r)
    return RC(r, c, f, r * c)


def solve_lc(l=None, c=None, f=None):
    """Ideal LC: f is the resonant frequency, z0 the characteristic impedance."""
    _check(l=l, c=c, f=f)
    if f is None:
        f = 1 / (2 * math.pi * math.sqrt(l * c))
    elif l is None:
        l = 1 / ((2 * math.pi * f) ** 2 * c)
    else:
        c = 1 / ((2 * math.pi * f) ** 2 * l)
    return LC(l, c, f, math.sqrt(l / c))


def _check(**given):
    known = [v for v in given.values() if v is not None]
    if len(known) != 2:
        raise ValueError(f"give exactly two of {', '.join(given)}")
    if any(v <= 0 for v in known):
        raise ValueError("values must be positive")
