"""Compare recomputed entries with the figures printed in the frozen manuscript."""
import argparse
import csv
from decimal import Decimal
import math
from pathlib import Path
from statistics import median
import sys
import unittest

HERE = Path(__file__).resolve().parent
SCORING = HERE / "scoring_rules"
sys.path.insert(0, str(SCORING))
sys.path.insert(0, str(HERE))
import tables as tab


def test_scoring():
    suite = unittest.defaultTestLoader.discover(str(SCORING), pattern="test_scoring.py")
    tab.require(suite.countTestCases() == 8, "Scorer tests missing")
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    tab.require(result.wasSuccessful(), "Scoring tests failed")


def check_margins():
    with (SCORING / "aggregate_counts.csv").open(encoding="utf-8", newline="") as f:
        checked = list(csv.DictReader(f))
    labels = tab.rows("labels")
    valid = tab.index("validity", lambda r: (r["dataset"], r["cell"]))
    tab.require(len(checked) == len(valid) == 84, "Incomplete table")
    seen = set()
    for r in checked:
        d, m = r["dataset"], r["cell"]
        ref = valid[d, m]
        seen.add((d, m))
        for col in ("explicit_outside_fine", "other_invalid_fine", "joint_valid",
                    "coarse_fine_consistent"):
            tab.require(r[col] == ref[col], "Validity " + d + " " + m)
        total, ok, hits, outside, other = tab.counts(
            r, "n fine_valid fine_correct explicit_outside_fine other_invalid_fine")
        items = [x for x in labels if x["dataset"] == d]
        tab.require(sum(int(x["test"]) for x in items) == total == ok + outside + other,
                    "Support " + d)
        tab.require(sum(int(x[m]) for x in items) == hits, "Hit count " + d)
    tab.require(seen == set(valid), "Dataset/cell coverage")
    rare = tab.index("minority_pairs", lambda r: (r["dataset"], r["label"], r["style"]))
    used = set()
    for s in tab.rows("split"):
        if s["split"] != "source":
            continue
        d = s["dataset"]
        items = [x for x in labels if x["dataset"] == d]
        cut = median(int(x["train"]) for x in items if int(x["train"]) > 0)
        for x in items:
            if not (int(x["test"]) and 0 < int(x["train"]) < cut):
                continue
            for style in tab.ENCODINGS:
                key = d, x["label"], style
                used.add(key)
                z, a, b, both = tab.counts(rare[key], "neither D_only G_only both")
                tab.require(min(z, a, b, both) >= 0 and z+a+b+both == int(x["test"])
                            and a+both == int(x["direct_"+style])
                            and b+both == int(x["coarse_"+style]), str(key))
    tab.require(used == set(rare) and len(used) == 201, "Minority support")
    print("PASS 84 scoring groups and 201 minority class/format margins")


def matches(value, text):
    if not math.isfinite(value):
        return False
    ref = Decimal(text)
    if "." not in text:
        return Decimal(str(value)) == ref
    half = Decimal("0.5").scaleb(ref.as_tuple().exponent)
    return abs(Decimal(str(value)) - ref) <= half + Decimal("1e-12")


def validate(points, ci=None):
    refs = set()
    n, m = 0, 0
    with (HERE / "reference.csv").open(encoding="utf-8", newline="") as f:
        for line, kind, panel, record, field, printed in list(csv.reader(f))[1:]:
            key = kind, panel, record, field
            tab.require(key not in refs, "Duplicate reference " + str(key))
            refs.add(key)
            if kind == "point":
                value = points[panel][int(record)][field]
                n += 1
            elif kind == "interval":
                if ci is None:
                    continue
                value = ci[panel][record][int(field)]
                m += 1
            else:
                raise ValueError(kind)
            tab.require(matches(value, printed),
                        f"Line {line}, {key}: got {value}, manuscript shows {printed}")
    tab.require(n == 619, "Missing numeric cells")
    print(f"PASS {n} table entries at printed precision")
    if ci is not None:
        tab.require(m == 94, "Missing interval endpoints")
        print(f"PASS {m} interval endpoints at printed precision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true", help="also check intervals with NumPy")
    args = parser.parse_args()
    tab.verify_hashes()
    print("PASS SHA-256 checksums")
    points = tab.calculate()
    check_margins()
    test_scoring()
    ci = None
    if args.intervals:
        import intervals
        ci = intervals.calculate()
    validate(points, ci)


    import supplement
    supplement.verify()
    import grid
    grid.verify()
