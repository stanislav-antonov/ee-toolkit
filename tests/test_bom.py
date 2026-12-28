"""Tests for ee.kicad and ee.bom. Run from the repo root: python3 -m unittest discover tests"""
import contextlib
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ee import bom, kicad
from ee.__main__ import main

MOUSER = "https://cz.mouser.com/ProductDetail/"
R0603, C0603 = "Resistor_SMD:R_0603_1608Metric", "Capacitor_SMD:C_0603_1608Metric"


def symbol(reference, value, footprint="", lib="Device:R", unit=1, dnp="no", in_bom="yes", paths=(), **fields):
    properties = {"Reference": reference, "Value": value, "Footprint": footprint, **fields}
    text = "".join(f'(property "{k.replace("_", " ") if k.startswith("Mouser") else k}" "{v}" (at 0 0 0))'
                   for k, v in properties.items())
    instances = "".join(f'(path "{path}" (reference "{ref}") (unit {unit}))' for path, ref in paths)
    if instances:
        instances = f'(instances (project "p" {instances}))'
    return f'(symbol (lib_id "{lib}") (unit {unit}) (in_bom {in_bom}) (dnp {dnp}) {text} {instances})'


def sheet(*nodes, uuid="root"):
    return f'(kicad_sch (version 20260306) (uuid "{uuid}") (lib_symbols (symbol "Device:R")) {" ".join(nodes)})'


class SchematicTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def write(self, text, name="top.kicad_sch"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
        return path

    def problems(self, *symbols):
        found = bom.check(bom.load(self.write(sheet(*symbols))))
        return [(p.level, ",".join(p.references), p.text) for p in found]

    def assertProblem(self, problems, level, references, text):
        self.assertTrue(any(p[0] == level and p[1] == references and text in p[2] for p in problems), problems)


class TestReader(SchematicTest):
    def test_fields_and_flags(self):
        path = self.write(sheet(
            symbol("R1", "10K", R0603, dnp="yes", in_bom="no", MPN="X \\\"1\\\" (a)"), symbol("#PWR01", "GND")))
        part, = kicad.read_schematic(path)
        self.assertEqual((part.reference, part.value, part.footprint), ("R1", "10K", R0603))
        self.assertEqual(part.fields["MPN"], 'X "1" (a)')
        self.assertTrue(part.dnp)
        self.assertFalse(part.in_bom)

    def test_sheet_used_twice_gives_two_parts(self):
        self.write(sheet(symbol("R1", "10K", paths=[("/root/a", "R1"), ("/root/b", "R2")]), uuid="sub"), "sub.kicad_sch")
        uses = [f'(sheet (uuid "{u}") (property "Sheetname" "{u}") (property "Sheetfile" "sub.kicad_sch"))' for u in "ab"]
        path = self.write(sheet(*uses))
        self.assertEqual([p.reference for p in kicad.read_schematic(path)], ["R1", "R2"])

    def test_other_files_are_rejected(self):
        for text in ("(kicad_pcb (version 1))", "hello", "(kicad_sch (version 1)", ""):
            with self.subTest(text), self.assertRaises(ValueError):
                kicad.read_schematic(self.write(text))


class TestPartNumbers(unittest.TestCase):
    def test_links(self):
        for url, expected in (
            (MOUSER + "Vishay/CRCW0603174RFKEAC?qs=E3Y5%2FA%3D%3D", "CRCW0603174RFKEAC"),
            ("https://cz.farnell.com/wurth-elektronik/744778002/power-inductor/dp/4360179", "744778002"),
            ("https://www.onsemi.com/pub/Collateral/FOD814-D.PDF", ""), ("~", ""), ("", ""),
        ):
            with self.subTest(url):
                self.assertEqual(bom.link_part_number(url), expected)

    def test_values_in_part_numbers(self):
        for mpn, value, size in (
            ("CRCW0603174RFKEAC", 174, "0603"), ("CRCW08051R24FKEA", 1.24, "0805"), ("CRCW06034K70FKEBC", 4700, "0603"),
            ("CRCW060349R9FKEAC", 49.9, "0603"), ("CRCW06031M00FKEAC", 1e6, "0603"), ("CRCW06030000Z0EA", 0, "0603"),
            ("RT0603BRD0788K7L", 88.7e3, "0603"), ("RC0603DR-07330KL", 330e3, "0603"), ("WSL2010R2500FEA", 0.25, "2010"),
            ("GCM188R71C104KA37J", 100e-9, "0603"), ("GRM31CR71E106MA12L", 10e-6, "1206"),
            ("GCQ1555C1H2R7WB01D", 2.7e-12, "0402"), ("GCQ1555C1HR50WB01D", 0.5e-12, "0402"),
            ("GCM1885C2A910FA16D", 91e-12, "0603"), ("0603YC470KAT2A", 47e-12, "0603"),
        ):
            with self.subTest(mpn):
                found, found_size = bom.decode_part_number(mpn)
                self.assertAlmostEqual(found, value, delta=1e-9 * value)
                self.assertEqual(found_size, size)
        for mpn in ("TPS23753APWR", "865060440001", "744062150", "BLM18EG221SN1D", ""):
            with self.subTest(mpn):
                self.assertIsNone(bom.decode_part_number(mpn))

    def test_comparison(self):
        for a, b, expected in (
            ("WP934RS/GD", "WP934RS-GD", "same"), ("POE30P-33L", "POE30P-33LD", "close"),
            ("FDT86246L", "FOD817A3SD", "different"), ("CX2016SA16000D0GSSCC", "CX2016SA25000H0FLJG1", "different"),
            ("TL431DBZ", "TLV431ACDBZR", "different"),
        ):
            with self.subTest(a):
                self.assertEqual(bom.compare_part_numbers(a, b), expected)

    def test_passive_values(self):
        for text, expected in (("10uF(50V)", 10e-6), ("1nF/2kV", 1e-9), ("330uF x 16V", 330e-6), ("4K7", 4700),
                               ("4.7K", 4700), ("0", 0), ("DC 5V", None), ("GSM", None)):
            with self.subTest(text):
                found = bom.passive_value(text)
                if expected is None:
                    self.assertIsNone(found)
                else:
                    self.assertAlmostEqual(found, expected, delta=1e-9 * expected)


class TestChecks(SchematicTest):
    GOOD = dict(footprint=R0603, Datasheet=MOUSER + "Vishay/CRCW060310K0FKEAC")

    def test_good_part(self):
        self.assertEqual(self.problems(symbol("R1", "10K", **self.GOOD)), [])

    def test_missing_data(self):
        found = self.problems(symbol("R1", "", R0603, MPN="A1"), symbol("J1", "UART", "Conn:X"), symbol("Q1", "2N7002", MPN="2N7002-7-F"))
        self.assertProblem(found, "error", "R1", "no value")
        self.assertProblem(found, "error", "J1", "no part number")
        self.assertProblem(found, "error", "Q1", "no footprint")

    def test_value_and_part_number_disagree(self):
        found = self.problems(symbol("R1", "174", **self.GOOD),
                              symbol("C1", "1uF", C0603, lib="Device:C", MPN="GRM31CR71E106MA12L"))
        self.assertProblem(found, "error", "R1", "is 10 k")
        self.assertProblem(found, "error", "C1", "is 10 µ")
        self.assertProblem(found, "error", "C1", "footprint is 0603")

    def test_field_and_link_disagree(self):
        found = self.problems(symbol("Q1", "FDT86246L", "X:SOT223", Manufacturer_Part_Number="FDT86246L",
                                     Datasheet=MOUSER + "onsemi/FOD817A3SD"))
        self.assertProblem(found, "error", "Q1", "link goes to FOD817A3SD")

    def test_name_and_link_disagree(self):
        found = self.problems(symbol("U2", "TL431DBZ", "X:SOT-23", lib="Ref:TL431", Datasheet=MOUSER + "TI/TLV431ACDBZR"),
                              symbol("Q2", "2N7002", "X:SOT-23", lib="FET:2N7002", Datasheet=MOUSER + "Diodes/2N7002-7-F"),
                              symbol("D7", "LORA TX/RX", "X:LED", lib="LED", Datasheet=MOUSER + "Kingbright/WP934RS-GD"))
        self.assertEqual(len(found), 1)
        self.assertProblem(found, "error", "U2", "TLV431ACDBZR")

    def test_references(self):
        found = self.problems(symbol("R1", "10K", **self.GOOD), symbol("R1", "10K", **self.GOOD),
                              symbol("R?", "10K", **self.GOOD), symbol("R2", "10K", **self.GOOD),
                              symbol("R2[RCS]", "10K", **self.GOOD))
        self.assertProblem(found, "error", "R1", "more than one part")
        self.assertProblem(found, "error", "R?", "not annotated")
        self.assertProblem(found, "warning", "R2,R2[RCS]", "same number")

    def test_units_of_one_part_are_not_duplicates(self):
        units = [symbol("U1", "LM358", "X:SO8", lib="Amp:LM358", unit=n, MPN="LM358DR") for n in (1, 2, 3)]
        self.assertEqual(self.problems(*units), [])
        self.assertEqual(len(bom.to_order(bom.load(self.write(sheet(*units))))), 1)

    def test_duplicate_reference_still_counts_both_parts(self):
        path = self.write(sheet(symbol("R1", "10K", **self.GOOD), symbol("R1", "4.7K", **self.GOOD)))
        self.assertEqual(len(bom.to_order(bom.load(path))), 2)

    def test_parts_left_out(self):
        path = self.write(sheet(symbol("R1", "10K", dnp="yes"), symbol("H1", "Hole", in_bom="no"),
                                symbol("R2", "10K", **self.GOOD)))
        items = bom.load(path)
        self.assertEqual(bom.check(items), [])
        text = bom.report(items, [])
        self.assertIn("Do not populate: R1", text)
        self.assertIn("Excluded from BOM: H1", text)

    def test_dnp_typed_as_a_value(self):
        self.assertProblem(self.problems(symbol("R35", "DNP", **self.GOOD)), "error", "R35", "Do not populate")

    def test_consistency(self):
        found = self.problems(symbol("R1", "0", R0603, MPN="ZERO1"), symbol("R2", "0", R0603, MPN="ZERO2"),
                              symbol("L1", "10uH", "X:L", lib="Device:L", MPN="XFL"),
                              symbol("L2", "15uH", "X:L", lib="Device:L", MPN="XFL"))
        self.assertProblem(found, "warning", "R1,R2", "more than one part number")
        self.assertProblem(found, "error", "L1,L2", "different values")

    def test_wrong_kind_of_footprint(self):
        found = self.problems(symbol("R10", "1.24", "Capacitor_SMD:C_0805_2012Metric", MPN="CRCW08051R24FKEA"))
        self.assertProblem(found, "warning", "R10", "C footprint")


class TestCommandLine(SchematicTest):
    def run_cli(self, path):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["bom", "check", path])
        return code, out.getvalue(), err.getvalue()

    def test_exit_codes(self):
        code, out, _ = self.run_cli(self.write(sheet(symbol("R1", "10K", **TestChecks.GOOD))))
        self.assertEqual(code, 0)
        self.assertIn("Ready to order", out)
        code, out, _ = self.run_cli(self.write(sheet(symbol("R1", "10K", R0603))))
        self.assertEqual(code, 1)
        self.assertIn("Not ready to order: 1 error", out)
        code, _, err = self.run_cli(os.path.join(self.folder, "missing.kicad_sch"))
        self.assertEqual(code, 1)
        self.assertIn("missing.kicad_sch", err)


if __name__ == "__main__":
    unittest.main()
