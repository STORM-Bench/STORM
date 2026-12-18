"""Synthetic answers only. Archive checks read aggregate counts and hashes."""
from bisect import bisect_left
import csv
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest

from scoring import CELLS, DATASETS, score, utk_leading, vocabulary, words

HERE = Path(__file__).resolve().parent


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


class SyntheticTests(unittest.TestCase):
    def test_every_menu_and_field_combination(self):
        for d, c in itertools.product(DATASETS, CELLS):
            cuts, fine, coarse = vocabulary(d, c)
            paired = c.startswith("coarse_")
            for y, label in fine.items():
                for g in coarse if paired else [None]:
                    with self.subTest(dataset=d, cell=c, fine=y, group=g):
                        raw = f"{coarse[g]} | {label}" if paired else label
                        r = score(d, c, raw, y)
                        self.assertEqual((r["status"], r["fine"], r["coarse"]), ("valid", y, g))
                        self.assertTrue(r["fine_valid"] and r["fine_correct"])
                        expected = g == bisect_left(cuts, y) if paired else None
                        self.assertIs(r["coarse_fine_consistent"], expected)
                        self.assertIs(r["coarse_correct"], expected)
                        self.assertIs(r["joint_valid"], True if paired else None)

    def test_hci_decades_and_groups(self):
        d = "HistoricalColor"
        self.assertEqual(score(d, "direct_text", "Nineteen-Fifties...")["fine"], 2)
        for malformed in ("nineteen forty-eight", "1940s", "forties", "nineteen forties (1)"):
            self.assertEqual(score(d, "direct_text", malformed, 1)["status"], "other_invalid")
        bad = score(d, "coarse_text", "mid | nineteen fifties", 2)
        self.assertTrue(bad["fine_correct"])
        self.assertFalse(bad["coarse_valid"])
        self.assertIsNone(bad["coarse_fine_consistent"])
        ok = score(d, "coarse_text", "MILD | nineteen  fifties", 2)
        self.assertTrue(ok["coarse_fine_consistent"])
        conflict = score(d, "coarse_text", "late | nineteen forties", 1)
        self.assertTrue(conflict["fine_correct"] and conflict["joint_valid"])
        self.assertFalse(conflict["coarse_fine_consistent"])
        self.assertFalse(conflict["coarse_correct"])

    def test_independent_fields_and_no_repair(self):
        for raw in ("1,2", "1｜2", "1|2|0", "0|117|", "2"):
            r = score("UTK", "coarse_numeric", raw, 2)
            self.assertEqual((r["fine"], r["coarse"], r["status"]), (None, None, "other_invalid"))
        r = score("SPAQ", "coarse_numeric", "1 |", 2)
        self.assertTrue(r["coarse_correct"])
        self.assertFalse(r["fine_correct"])
        self.assertIsNone(r["coarse_fine_consistent"])
        r = score("SPAQ", "coarse_numeric", "| 2", 2)
        self.assertTrue(r["fine_correct"])
        self.assertFalse(r["coarse_correct"])
        for raw in ("3 (good)", "3 (bad)", "3", "3(good)", "3 (good) because", "5 (great)"):
            results = [score("SPAQ", "direct_mixed", raw, y) for y in (None, 0, 3)]
            self.assertIsNone(results[0]["fine_correct"])
            self.assertEqual(len({(r["fine"], r["status"]) for r in results}), 1)
            self.assertIs(results[2]["fine_correct"], raw == "3 (good)")
        r = score("APTOS", "coarse_numeric", "1|1", 4)
        self.assertTrue(r["coarse_fine_consistent"])
        self.assertFalse(r["fine_correct"] or r["coarse_correct"])

    def test_whole_field_range(self):
        cases = [
            ("UTK", "direct_mixed", "0 (infant (2-6))", "other_invalid"),
            ("UTK", "direct_mixed", "0 (infant).", "explicit_out_of_range"),
            ("UTK", "direct_mixed", "12 (thirteen)", "other_invalid"),
            ("UTK", "direct_numeric", "117..", "other_invalid"),
            ("UTK", "direct_numeric", "117 | 118", "other_invalid"),
            ("UTK", "coarse_numeric", "9 | +117", "explicit_out_of_range"),
            ("UTK", "direct_numeric", "-5", "valid"),
            ("UTK", "direct_numeric", "+5", "other_invalid"),
            ("UTK", "direct_numeric", "005", "other_invalid"),
            ("UTK", "direct_text", "one hundred fifty", "explicit_out_of_range"),
            ("UTK", "direct_text", "one hundred fifty-one", "other_invalid"),
            ("CACD", "direct_numeric", "thirteen", "explicit_out_of_range"),
            ("Morph", "direct_text", "seventy-eight", "explicit_out_of_range"),
            ("Adience", "direct_text", "nine", "other_invalid"),
            ("AVA", "direct_text", "9", "explicit_out_of_range"),
            ("SPAQ", "coarse_mixed", "2 (above fair) | 2 (fair)", "valid"),
        ]
        for d, c, raw, expected in cases:
            with self.subTest(dataset=d, cell=c, answer=raw):
                self.assertEqual(score(d, c, raw)["status"], expected)
        self.assertEqual(score("UTK", "direct_numeric", "-5")["fine"], 5)

    def test_separate_prefix(self):
        for raw, expected in [(" 0 (infant (2-6))", 0), ("-5", -5), ("+123()", 123),
                              ("117.", None), ("117.2", None), ("0a", None),
                              ("0|3", None), ("０", None), ("8 years", 8)]:
            self.assertEqual(utk_leading("direct_mixed", raw), expected)
        self.assertEqual(utk_leading("coarse_numeric", "3| 119"), 119)
        self.assertIsNone(utk_leading("coarse_numeric", "3| 119|4"))
        with self.assertRaises(ValueError):
            utk_leading("direct_text", "zero")

    def test_bad_inputs(self):
        for args in [("HCI", "direct_text", ""), ("UTK", "other_mixed", ""),
                     ("UTK", "direct_numeric", "3", 0), ("AVA", "direct_text", "", False)]:
            with self.assertRaises(ValueError):
                score(*args)
        with self.assertRaises(TypeError):
            score("UTK", "direct_numeric", 5)

    def test_cli(self):
        data = '{"raw":"0 (infant (2-6))","target":17}\n{"raw":"17 (seventeen)"}\n'
        p = subprocess.run([sys.executable, "-B", str(HERE / "scoring.py"), "UTK",
                            "direct_mixed", "--leading"], input=data, text=True,
                           capture_output=True, check=True)
        a, b = map(json.loads, p.stdout.splitlines())
        self.assertTrue(a["diagnostic_outside"])
        self.assertEqual(a["status"], "other_invalid")
        self.assertFalse(a["fine_correct"])
        self.assertIsNone(b["fine_correct"])
        self.assertEqual(b["fine"], 17)
        self.assertNotIn("raw", a)


class AggregateChecks(unittest.TestCase):
    def test_reference_fingerprints(self):
        audit = json.loads((HERE / "archive_audit.json").read_text(encoding="utf-8"))
        keys = list(itertools.product(DATASETS, CELLS))
        menus = []
        for d, c in keys:
            cuts, f, g = vocabulary(d, c)
            menus.append([d, c, cuts, list(f.items()), list(g.items())])
        self.assertEqual(digest(menus), audit["vocabulary_sha256"])
        self.assertEqual(digest([words(i) for i in range(151)]), audit["age_words_sha256"])
        with (HERE / "aggregate_counts.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = [[d, c] + [int(x) if x else None for x in xs] for d, c, *xs in reader]
        self.assertEqual([(r[0], r[1]) for r in rows], keys)
        self.assertEqual(digest(rows), audit["counts_sha256"])
        self.assertEqual({k: sum(r[i] or 0 for r in rows) for i, k in enumerate(header) if i >= 2},
                         audit["totals"])
        for c in CELLS:
            self.assertEqual(sum(r[2] for r in rows if r[1] == c), 80382)
        for d, c, n, valid, correct, outside, other, gv, gc, joint, agree in rows:
            self.assertEqual(n, valid + outside + other)
            self.assertLessEqual(correct, valid)
            if c.startswith("direct_"):
                self.assertEqual([gv, gc, joint, agree], [None] * 4)
            else:
                self.assertTrue(agree <= joint <= min(gv, valid) and gc <= gv <= n)


if __name__ == "__main__":
    unittest.main()
