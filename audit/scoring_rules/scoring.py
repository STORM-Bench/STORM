"""Offline 3B Lite six-cell scorer. Standard library only. See README.md."""
import argparse
from bisect import bisect_left
from functools import lru_cache
import json
import re
import sys
from types import MappingProxyType

DATASETS = tuple(sorted((
    "AVA", "TAD66K", "Aesthetic", "SPAQ", "ChallengeDB", "KonIQ",
    "Eyepacs", "DeepDRiD", "APTOS", "Adience", "HistoricalColor",
    "CACD", "Morph", "UTK",
)))
CELLS = tuple(sorted(mode + "_" + style for mode in ("direct", "coarse")
                     for style in ("numeric", "text", "mixed")))
_AGES = {"CACD": (14, 62), "Morph": (16, 77), "UTK": (1, 116)}
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def words(n):
    """Archive spelling for whole ages in the audit vocabulary."""
    if not 0 <= n <= 150:
        raise ValueError("Age word table covers 0 through 150")
    if n < 20:
        return _ONES[n]
    if n >= 100:
        return "one hundred" + (" " + words(n - 100) if n > 100 else "")
    return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")


def _spec(ds):
    # First fine ID, fine names, inclusive upper bounds, coarse names.
    if ds in ("AVA", "TAD66K", "Aesthetic"):
        return (0, ("unacceptable", "flawed", "average", "professional", "excellent"),
                (1, 2, 4), ("below average", "average", "above average"))
    if ds in ("SPAQ", "ChallengeDB", "KonIQ"):
        return (0, ("bad", "poor", "fair", "good", "excellent"),
                (1, 2, 4), ("below fair", "fair", "above fair"))
    if ds in ("Eyepacs", "DeepDRiD", "APTOS"):
        return (0, ("no retinopathy", "mild NPDR", "moderate NPDR", "severe NPDR", "PDR"),
                (0, 2, 4), ("normal", "early", "advanced"))
    if ds == "Adience":
        return (0, ("zero to two years", "four to six years", "eight to thirteen years",
                    "fifteen to twenty years", "twenty-five to thirty-two years",
                    "thirty-eight to forty-three years", "forty-eight to fifty-three years",
                    "over sixty years"), (1, 3, 5, 7), ("baby", "teenager", "adult", "elder"))
    if ds == "HistoricalColor":
        return (0, ("nineteen thirties", "nineteen forties", "nineteen fifties",
                    "nineteen sixties", "nineteen seventies"), (1, 2, 4),
                ("early", "mild", "late"))
    if ds not in _AGES:
        raise ValueError("Unknown dataset. Use a key from DATASETS")
    lo, hi = _AGES[ds]
    names = tuple(words(i) for i in range(lo, hi + 1))
    if ds == "UTK":
        return lo, names, (7, 24, 47, hi), ("baby", "teenager", "adult", "elder")
    return lo, names, (24, 47, hi), ("teenager", "adult", "elder")


def _norm(s):
    return " ".join(s.lower().strip().rstrip(".").replace("-", " ").split())


@lru_cache(maxsize=84)
def vocabulary(dataset, cell):
    """Return inclusive cuts and read-only fine and coarse ID-to-label maps."""
    if cell not in CELLS:
        raise ValueError("Unknown cell. Use a key from CELLS")
    lo, names, cuts, groups = _spec(dataset)
    style = cell.split("_")[1]

    def labels(items, start):
        def label(i, name):
            if style == "numeric":
                return str(i)
            if style == "text":
                return name
            return f"{i} ({name})"
        return MappingProxyType({i: label(i, name) for i, name in enumerate(items, start)})

    return cuts, labels(names, lo), labels(groups, 0)


@lru_cache(maxsize=84)
def _inverse(dataset, cell):
    _, fine, coarse = vocabulary(dataset, cell)
    return tuple({_norm(label): i for i, label in menu.items()} for menu in (fine, coarse))


_AGE_WORDS = {_norm(words(i)): i for i in range(151)}
_INTEGER_FIELD = re.compile(r"([+-]?\d+)(?:\s*\([^()]*\))?\.?")


def _outside(dataset, field, lo, hi):
    match = _INTEGER_FIELD.fullmatch(field)
    if match:
        return not lo <= int(match[1]) <= hi
    if dataset in _AGES:
        age = _AGE_WORDS.get(_norm(field))
        return age is not None and not lo <= age <= hi
    return False


def score(dataset, cell, raw, target=None):
    """Parse without a reference. Optionally compare to an integer fine target."""
    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    cuts, labels, _ = vocabulary(dataset, cell)
    fine_map, group_map = _inverse(dataset, cell)
    paired = cell.startswith("coarse_")
    parts = raw.strip().split("|")
    shape_ok = len(parts) == (2 if paired else 1)
    field = parts[-1].strip() if shape_ok else ""
    fine = fine_map.get(_norm(field if paired else raw))
    coarse = group_map.get(_norm(parts[0])) if paired and shape_ok else None
    joint = fine is not None and coarse is not None
    if fine is not None:
        status = "valid"
    elif _outside(dataset, field, next(iter(labels)), cuts[-1]):
        status = "explicit_out_of_range"
    else:
        status = "other_invalid"
    if target is not None and (type(target) is not int or target not in labels):
        raise ValueError("target must be a valid integer fine ID")
    return dict(
        fine=fine, coarse=coarse, status=status, fine_valid=fine is not None,
        fine_correct=fine == target if target is not None else None,
        coarse_valid=coarse is not None if paired else None,
        coarse_correct=coarse == bisect_left(cuts, target) if paired and target is not None else None,
        joint_valid=joint if paired else None,
        coarse_fine_consistent=coarse == bisect_left(cuts, fine) if joint else None,
    )


def utk_leading(cell, raw):
    """Separate UTK sensitivity check. Return the signed prefix or None."""
    if cell not in CELLS or cell.endswith("_text"):
        raise ValueError("UTK diagnostic requires numeric or mixed output")
    if cell.startswith("coarse_"):
        parts = raw.strip().split("|")
        if len(parts) != 2:
            return None
        raw = parts[1]
    match = re.match(r"^\s*([+-]?[0-9]+)(?=\s|\(|\Z)", raw)
    return int(match[1]) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("--leading", action="store_true", help="add the separate UTK diagnostic")
    args = parser.parse_args()
    if args.leading and (args.dataset != "UTK" or args.cell.endswith("_text")):
        parser.error("--leading requires UTK numeric or mixed output")
    for i, line in enumerate(sys.stdin, 1):
        try:
            row = json.loads(line)
            result = score(args.dataset, args.cell, row["raw"], row.get("target"))
            if args.leading:
                prefix = utk_leading(args.cell, row["raw"])
                result["diagnostic_prefix"] = prefix
                result["diagnostic_outside"] = prefix is not None and not 1 <= prefix <= 116
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            parser.error(f"Invalid input on line {i} ({type(exc).__name__})")
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
