"""Check that a KiCad schematic holds everything needed to order its parts.

The schematic is the only source: fix problems there, never in an exported BOM.
A part can be identified by a part number field, by a distributor product link
in any field, or both. Where there is more than one source, they must agree.
"""
import re
from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from . import kicad, units

ERROR, WARNING = "error", "warning"

MPN_FIELDS = ("MPN", "Manufacturer_Part_Number", "Manufacturer Part Number", "Mfr. Part #", "PartNumber")
MANUFACTURER_FIELDS = ("Manufacturer", "Manufacturer_Name", "MANUFACTURER", "Mfr.")

# Parts whose value is normally a part number
_NAMED_PARTS = re.compile(r"^(D|Q|U|IC|Y|X|T|L)\d")
_METRIC_SIZE = re.compile(r"_(\d{4})_\d{4}Metric")
_MURATA_SIZE = {"03": "0201", "15": "0402", "18": "0603", "21": "0805", "31": "1206", "32": "1210"}


@dataclass
class Item:
    """One reference with what is known about its order data."""
    reference: str
    value: str
    footprint: str
    symbol: str
    field_mpn: str
    link_mpn: str
    manufacturer: str
    fitted: bool
    in_bom: bool
    unit: str = "1"

    @property
    def mpn(self):
        return self.field_mpn or self.link_mpn


@dataclass(frozen=True)
class Problem:
    level: str
    references: tuple
    text: str


def load(path):
    return [_item(part) for part in kicad.read_schematic(path)]


def check(items):
    """All problems found, errors first."""
    problems = []

    def add(level, found, text):
        problems.append(Problem(level, tuple(sorted({i.reference for i in found}, key=natural)), text))

    _check_references(items, add)
    items = to_order(items)
    grouped = defaultdict(list)
    for item in items:
        for level, text in _check_item(item):
            grouped[level, text].append(item)
    for (level, text), found in grouped.items():
        add(level, found, text)
    _check_consistency(items, add)
    return sorted(problems, key=lambda p: (p.level != ERROR, natural(p.references[0]) if p.references else []))


def to_order(items):
    """Parts to buy: one item per physical part, without those left out on purpose."""
    wanted = [i for i in items if i.in_bom and i.fitted]
    # The units of a multi-unit part share a reference. The same unit twice is
    # an annotation mistake, so both are kept and counted.
    first_units = defaultdict(set)
    for item in wanted:
        first_units[item.reference].add(item.unit)
    return [i for i in wanted if i.unit == min(first_units[i.reference])]


def natural(reference):
    """Sort key that puts R2 before R10."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.findall(r"\d+|\D+", reference)]


# =========================
# Reading part numbers
# =========================
def link_part_number(url):
    """Part number from a Mouser or Farnell product link, or ''."""
    parts = urlsplit(url.strip())
    path = [p for p in unquote(parts.path).split("/") if p]
    host = parts.netloc.lower()
    if "mouser." in host and "ProductDetail" in path:
        after = path[path.index("ProductDetail") + 1:]
        return after[-1] if after else ""
    if "farnell." in host and "dp" in path[2:]:
        return path[1].upper()
    return ""


def decode_part_number(mpn):
    """(value, imperial size) written in a resistor or capacitor part number, or None."""
    def ohms(text):
        return units.parse(text if text[0] != "R" else "0" + text)

    def farads(text):
        if "R" in text:
            return float(text.replace("R", ".")) * 1e-12
        return int(text[:2]) * 10 ** int(text[2]) * 1e-12

    m = re.match(r"^CRCW(\d{4})(\d+[RKM]\d*|0000)(?=[A-Z])", mpn)              # Vishay
    if m:
        return ohms(m[2]), m[1]
    m = re.match(r"^WSL(\d{4})(R\d{4})", mpn)                                  # Vishay shunts
    if m:
        return ohms(m[2]), m[1]
    m = re.match(r"^(?:RC|RT|AC|AT)(\d{4})[A-Z]{2}[A-Z-]\d{2}(\d+[RKM]\d*)L$", mpn)  # Yageo
    if m:
        return ohms(m[2]), m[1]
    m = re.match(r"^G[A-Z]{2}(\d{2})[0-9A-Z]{3}\d[A-Z](\d{3}|\dR\d|R\d{2})[A-Z]", mpn)  # Murata
    if m:
        return farads(m[2]), _MURATA_SIZE.get(m[1])
    m = re.match(r"^(\d{4})[0-9A-Z][A-Z](\d{3}|\dR\d)[A-Z]", mpn)              # Kyocera AVX
    if m:
        return farads(m[2]), m[1]
    return None


def _item(part):
    def pick(names):
        return next((part.fields[n].strip() for n in names if part.fields.get(n, "").strip() not in ("", "~")), "")

    link = next((n for n in (link_part_number(v) for v in part.fields.values()) if n), "")
    return Item(part.reference, part.value.strip(), part.footprint.strip(), part.symbol, pick(MPN_FIELDS), link,
                pick(MANUFACTURER_FIELDS), not part.dnp, part.in_bom, part.unit)


def _plain(text):
    return re.sub(r"[^0-9A-Z]", "", text.upper())


def compare_part_numbers(a, b):
    """'same', 'close' (probably packaging or a variant) or 'different'."""
    a, b = _plain(a), _plain(b)
    if a == b:
        return "same"
    common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return "close" if common >= 0.7 * min(len(a), len(b)) else "different"


def passive_value(text):
    """Number at the start of values such as '10uF(50V)' or '1nF/2kV', or None."""
    m = re.match(r"^\s*[\d.]+\s*[a-zA-Zµμ]*\d*[a-zA-Z]*", text)
    try:
        return units.parse(m[0]) if m else None
    except ValueError:
        return None


# =========================
# Checks
# =========================
def _check_references(items, add):
    unnumbered = [i for i in items if "?" in i.reference or not re.search(r"\d", i.reference)]
    if unnumbered:
        add(ERROR, unnumbered, "not annotated")

    by_reference = defaultdict(list)
    for item in items:
        by_reference[item.reference].append(item)
    for reference, found in by_reference.items():
        if len({i.unit for i in found}) < len(found) and "?" not in reference:
            add(ERROR, found, "used for more than one part: " + ", ".join(sorted(i.value for i in found)))

    # C10 and C10[CVC1] are different parts, but easy to mix up on a board or at an assembler
    by_base = defaultdict(set)
    for reference in by_reference:
        by_base[re.sub(r"\[.*\]$", "", reference)].add(reference)
    clashes = [r for refs in by_base.values() if len(refs) > 1 for r in refs]
    if clashes:
        add(WARNING, [i for i in items if i.reference in clashes],
            "same number used twice, told apart only by the [name]")


def _check_item(item):
    if item.symbol.split(":")[-1].startswith("TestPoint") or "TestPoint" in item.footprint:
        yield WARNING, "test point, set 'Exclude from bill of materials' in KiCad"
        return
    if item.value.upper() in ("DNP", "DNF", "NC", "NOT FITTED"):
        yield ERROR, f"value is {item.value}, but it would be ordered: tick 'Do not populate' in KiCad"
        return
    if not item.value or item.value in ("~", "?"):
        yield ERROR, "no value"
    if not item.footprint:
        yield ERROR, "no footprint"
    if not item.mpn:
        yield ERROR, "no part number and no product link"
        return

    if item.field_mpn and item.link_mpn:
        result = compare_part_numbers(item.field_mpn, item.link_mpn)
        if result == "different":
            yield ERROR, f"part number is {item.field_mpn}, but the link goes to {item.link_mpn}"
        elif result == "close":
            yield WARNING, f"part number is {item.field_mpn}, but the link goes to {item.link_mpn} (variant or packaging?)"
    elif _NAMED_PARTS.match(item.reference) and passive_value(item.value) is None and re.search(r"\d", item.value):
        result = compare_part_numbers(item.value, item.mpn)
        if result == "different":
            yield ERROR, f"value is {item.value}, but the part is {item.mpn}"
        elif result == "close" and not _plain(item.mpn).startswith(_plain(item.value)):
            yield WARNING, f"value is {item.value}, but the part is {item.mpn} (variant?)"

    decoded = decode_part_number(item.mpn.upper())
    if decoded:
        number, size = decoded
        value = passive_value(item.value)
        if value is None:
            yield WARNING, f"cannot read the value {item.value!r}"
        elif abs(value - number) > 0.005 * max(value, number):
            yield ERROR, f"value is {item.value}, but {item.mpn} is {units.fmt(number)}"
        footprint = _METRIC_SIZE.search(item.footprint)
        if footprint and size and footprint[1] != size:
            yield ERROR, f"footprint is {footprint[1]}, but {item.mpn} is {size}"

    kind = item.symbol.split(":")[-1].split("_")[0]
    prefix = item.footprint.split(":")[-1].split("_")[0]
    if kind in ("R", "C", "L") and prefix in ("R", "C", "L") and kind != prefix:
        yield WARNING, f"{kind} symbol with a {prefix} footprint ({item.footprint.split(':')[-1]})"


def _check_consistency(items, add):
    by_mpn, by_value = defaultdict(list), defaultdict(list)
    for item in items:
        value = passive_value(item.value)
        if not item.mpn or value is None:
            continue
        by_mpn[_plain(item.mpn)].append((value, item))
        rest = re.sub(r"^\s*[\d.]+\s*[a-zA-Zµμ]*\d*[a-zA-Z]*", "", item.value).strip()  # e.g. (50V)
        by_value[item.symbol, value, rest, item.footprint].append(item)
    for found in by_mpn.values():
        if len({v for v, _ in found}) > 1:
            values = ", ".join(sorted({i.value for _, i in found}))
            add(ERROR, [i for _, i in found], f"{found[0][1].mpn} is used for different values: {values}")
    for found in by_value.values():
        if len({_plain(i.mpn) for i in found}) > 1:
            numbers = ", ".join(sorted({i.mpn for i in found}))
            add(WARNING, found, f"{found[0].value} uses more than one part number: {numbers}")


# =========================
# Report
# =========================
def report(items, problems):
    parts = to_order(items)
    lines = len({(_plain(i.mpn) or (i.value, i.footprint)) for i in parts})
    out = [f"{len(parts)} parts to fit, {lines} different"]
    left_out = {"Do not populate": [i for i in items if not i.fitted],
                "Excluded from BOM": [i for i in items if i.fitted and not i.in_bom]}
    for title, found in left_out.items():
        if found:
            out.append(f"{title}: {_join({i.reference for i in found})}")
    for level, title in ((ERROR, "Errors, fix before ordering"), (WARNING, "Warnings, worth a look")):
        found = [p for p in problems if p.level == level]
        if found:
            out.append(f"\n{title}")
            out.extend(f"  {_join(p.references, None if level == ERROR else 10)}: {p.text}" for p in found)

    fields = sum(bool(i.field_mpn) for i in parts)
    links = sum(bool(i.link_mpn and not i.field_mpn) for i in parts)
    out.append(f"\nPart numbers: {fields} from a field, {links} only from a link, {len(parts) - fields - links} missing")
    errors = sum(p.level == ERROR for p in problems)
    out.append("Ready to order" if not errors else f"Not ready to order: {errors} error{'s' * (errors != 1)}")
    return "\n".join(out)


def _join(references, limit=None):
    names = sorted(references, key=natural)
    if limit and len(names) > limit:
        return ", ".join(names[:limit]) + f" and {len(names) - limit} more"
    return ", ".join(names)
