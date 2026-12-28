"""Read the parts of a KiCad schematic (version 7 or later), including sub-sheets."""
import os
import re
from dataclasses import dataclass, field

_TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()"]+)')
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}


@dataclass
class Part:
    reference: str
    value: str
    footprint: str
    symbol: str                 # library symbol, e.g. Device:R
    fields: dict = field(default_factory=dict)
    dnp: bool = False           # do not populate
    in_bom: bool = True
    unit: str = "1"             # multi-unit parts have one symbol per unit


def parse(text):
    """S-expression to nested lists of strings."""
    stack = [[]]
    for match in _TOKEN.finditer(text):
        string, bracket, atom = match.groups()
        if bracket == "(":
            stack.append([])
        elif bracket == ")":
            if len(stack) < 2:
                raise ValueError("not a KiCad file: unbalanced brackets")
            done = stack.pop()
            stack[-1].append(done)
        elif atom is not None:
            stack[-1].append(atom)
        else:
            stack[-1].append(re.sub(r"\\(.)", lambda m: _ESCAPES.get(m[1], m[1]), string))
    if len(stack) != 1 or not stack[0]:
        raise ValueError("not a KiCad file: unbalanced brackets")
    return stack[0][0]


def read_schematic(path):
    """All placed parts, one entry per symbol unit, without power symbols."""
    root = _load(path)
    return list(_sheet_parts(root, os.path.dirname(os.path.abspath(path)), "/" + _first(root, "uuid", "")))


def _load(path):
    with open(path, encoding="utf-8") as file:
        tree = parse(file.read())
    if not isinstance(tree, list) or not tree or tree[0] != "kicad_sch":
        raise ValueError(f"{path} is not a KiCad schematic")
    return tree


def _sheet_parts(sheet, folder, sheet_path):
    for node in _nodes(sheet, "symbol"):
        fields = _properties(node)
        reference = _instance_reference(node, sheet_path) or fields.get("Reference", "")
        if reference.startswith("#"):
            continue  # power symbols and flags
        yield Part(reference, fields.pop("Value", ""), fields.pop("Footprint", ""), _first(node, "lib_id", ""),
                   {k: v for k, v in fields.items() if k != "Reference"},
                   dnp=_first(node, "dnp", "no") == "yes", in_bom=_first(node, "in_bom", "yes") == "yes",
                   unit=_first(node, "unit", "1"))
    for node in _nodes(sheet, "sheet"):
        fields = _properties(node)
        name = fields.get("Sheetfile") or fields.get("Sheet file")
        if name:
            path = os.path.join(folder, name)
            yield from _sheet_parts(_load(path), os.path.dirname(path), f"{sheet_path}/{_first(node, 'uuid', '')}")


def _instance_reference(symbol, sheet_path):
    # A sheet used twice has one symbol with a reference per use
    for instances in _nodes(symbol, "instances"):
        for project in _nodes(instances, "project"):
            for path in _nodes(project, "path"):
                if path[1] == sheet_path:
                    return _first(path, "reference")
    return None


def _nodes(tree, name):
    return [n for n in tree if isinstance(n, list) and n and n[0] == name]


def _first(tree, name, default=None):
    found = _nodes(tree, name)
    return found[0][1] if found and len(found[0]) > 1 else default


def _properties(node):
    # KiCad 10 may put a flag such as "private" before the name
    result = {}
    for prop in _nodes(node, "property"):
        texts = [x for x in prop[1:] if isinstance(x, str)]
        if len(texts) >= 2:
            result[texts[-2]] = texts[-1]
    return result
