"""Command line for the ee tools."""
import argparse
import sys

from . import bom, divider, eseries, rc
from .units import fmt, parse


def value(text):
    try:
        return parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def cmd_near(args):
    below, above = eseries.neighbours(args.value, args.series)
    best = eseries.nearest(args.value, args.series)
    print(f"{args.series} nearest : {fmt(best)}  ({best / args.value - 1:+.2%})")
    print(f"below / above : {fmt(below)} / {fmt(above)}")
    for title, parallel, sign in (("sum a + b", False, "+"), ("a || b = ab/(a+b)", True, "||")):
        print(f"\n{title}")
        for a, b, result in eseries.pairs(args.value, args.series, parallel):
            print(f"  {fmt(a):>8} {sign} {fmt(b):<8} = {fmt(result, digits=4)}  ({result / args.value - 1:+.3%})")


def cmd_div(args):
    results = divider.design(
        args.target, vref=args.ref, vin=args.vin, upper=args.upper, lower=args.lower,
        series=args.series, tol=args.tol / 100, source_tol=args.source_tol / 100,
        total=(args.min_total, args.max_total), count=args.count)
    if not results:
        raise ValueError("no pair found, widen --min-total / --max-total")
    print(f"{'upper':>9} {'lower':>9} {'Vout':>9} {'error':>8}   {'worst case':<20} current")
    for d in results:
        worst = f"{fmt(d.vmin, 'V', 4)} - {fmt(d.vmax, 'V', 4)}"
        print(f"{fmt(d.upper):>9} {fmt(d.lower):>9} {fmt(d.vout, 'V', 4):>9} {d.error:>+8.2%}   "
              f"{worst:<20} {fmt(d.current, 'A')}")


def cmd_rc(args):
    s = rc.solve_rc(args.r, args.c, args.f)
    print(f"R   : {fmt(s.r, 'Ω', 4)}\nC   : {fmt(s.c, 'F', 4)}\n"
          f"f   : {fmt(s.f, 'Hz', 4)}\ntau : {fmt(s.tau, 's', 4)}")


def cmd_lc(args):
    s = rc.solve_lc(args.l, args.c, args.f)
    print(f"L  : {fmt(s.l, 'H', 4)}\nC  : {fmt(s.c, 'F', 4)}\n"
          f"f  : {fmt(s.f, 'Hz', 4)}\nZ0 : {fmt(s.z0, 'Ω', 4)}")


def cmd_bom_check(args):
    items = bom.load(args.schematic)
    problems = bom.check(items)
    print(bom.report(items, problems))
    return int(any(p.level == bom.ERROR for p in problems))


def build_parser():
    parser = argparse.ArgumentParser(prog="ee", description="General electronics tools")
    commands = parser.add_subparsers(dest="command", required=True)

    def add_series(p):
        p.add_argument("--series", type=str.upper, choices=eseries.SERIES, default="E96")

    p = commands.add_parser("near", help="nearest preferred value and best pairs")
    p.add_argument("value", type=value)
    add_series(p)
    p.set_defaults(run=cmd_near)

    p = commands.add_parser("div", help="resistor divider for a target voltage")
    p.add_argument("target", type=value, help="wanted output voltage")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--ref", type=value, help="regulator reference voltage (feedback divider)")
    source.add_argument("--vin", type=value, help="input voltage (plain divider)")
    p.add_argument("--upper", type=value, help="fix the upper resistor")
    p.add_argument("--lower", type=value, help="fix the lower resistor")
    add_series(p)
    p.add_argument("--tol", type=float, default=1.0, help="resistor tolerance in %% (default 1)")
    p.add_argument("--source-tol", type=float, default=0.0, help="reference or input tolerance in %%")
    p.add_argument("--min-total", type=value, default=10e3, help="lowest upper + lower (default 10k)")
    p.add_argument("--max-total", type=value, default=100e3, help="highest upper + lower (default 100k)")
    p.add_argument("--count", type=int, default=5)
    p.set_defaults(run=cmd_div)

    p = commands.add_parser("rc", help="RC cutoff: give two of --r --c --f")
    for name in ("--r", "--c", "--f"):
        p.add_argument(name, type=value)
    p.set_defaults(run=cmd_rc)

    p = commands.add_parser("lc", help="LC resonance: give two of --l --c --f")
    for name in ("--l", "--c", "--f"):
        p.add_argument(name, type=value)
    p.set_defaults(run=cmd_lc)

    p = commands.add_parser("bom", help="check the parts of a KiCad schematic")
    actions = p.add_subparsers(dest="action", required=True)
    p = actions.add_parser("check", help="is every part ready to order?")
    p.add_argument("schematic", help="the top-level .kicad_sch file")
    p.set_defaults(run=cmd_bom_check)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.run(args) or 0
    except (ValueError, OSError) as error:
        print(f"ee {args.command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
