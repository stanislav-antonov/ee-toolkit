"""Read and print engineering values: 4k7, 2n2, 13.56M, 0R5, 10uF."""
import math
import re

PREFIXES = {
    "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3,
    "": 1.0, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
}
_ALIASES = {"µ": "u", "μ": "u", "K": "k", "R": ""}
_BY_EXPONENT = {-15: "f", -12: "p", -9: "n", -6: "µ", -3: "m",
                0: "", 3: "k", 6: "M", 9: "G", 12: "T"}

_PATTERN = re.compile(
    r"^(?P<sign>[+-]?)"
    r"(?P<number>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
    r"\s*(?P<prefix>[fpnuµμmkKRMGT]?)"
    r"(?P<fraction>\d*)"
    r"\s*(?:ohms?|Ω|Ω|Hz|F|H|V|A|W|s)?$"
)


def parse(text):
    """Convert text to a float. Case matters: 'm' is milli, 'M' is mega."""
    if isinstance(text, (int, float)):
        return float(text)
    match = _PATTERN.match(text.strip())
    if not match:
        raise ValueError(f"cannot read {text!r} as a value (examples: 4k7, 2n2, 13.56M, 0R5)")
    number, prefix, fraction = match["number"], match["prefix"], match["fraction"]
    if fraction:
        # 4k7 style: the prefix stands in for the decimal point
        if not prefix or not number.isdigit():
            raise ValueError(f"cannot read {text!r} as a value")
        number = f"{number}.{fraction}"
    exponent = PREFIXES[_ALIASES.get(prefix, prefix)]
    value = float(number) * exponent
    return -value if match["sign"] == "-" else value


def fmt(value, unit="", digits=3):
    """Format with an SI prefix, e.g. fmt(1.59e-10, 'F') -> '159 pF'."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g} {unit}".strip()
    # Round first, so 999.9 becomes 1 k and not 1000
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    exponent = int(exponent)
    group = min(max(exponent // 3 * 3, -15), 12)
    decimals = max(digits - 1 - (exponent - group), 0)
    text = f"{float(mantissa) * 10.0 ** (exponent - group):.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text} {_BY_EXPONENT[group]}{unit}".strip()
