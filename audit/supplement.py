"""STORM historical: split, sensitivity, 7B and historical checks. No training or inference."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tables as tab

require = tab.require


def calculate():
    results = {}

    def record(table, group, **values):
        for field, value in values.items():
            key = table, group, field
            require(key not in results, f"Duplicate {key}")
            results[key] = value

    splits = tab.index("split", lambda r: r["dataset"])
    totals = Counter()
    sizes = {}
    for row in tab.rows("counts"):
        name = row["dataset"]
        i, f, l, t = tab.counts(row, "inventory full lite test")
        require(name not in sizes and i >= f+t and 0 <= l <= f, name)
        require(tab.counts(splits[name], "train_n test_n") == [l,t], name)
        sizes[name] = t
        quantities = dict(full=f, lite=l, test=t)
        record("1", name, inventory=i, **quantities)
        record("C1" if splits[name]["domain"] in ("IQA","IAA") else "C2",
               name, **quantities)
        totals.update(dict(inventory=i, **quantities))
    require(len(sizes) == len(splits) == 14 and totals["test"] == 80382, "Splits")
    record("1", "Total", **totals)

    for r in tab.rows("boundaries"):
        n, a, b, g, l, before, after = tab.counts(
            r, "n original alternative gain loss sum_before sum_after")
        require(n == sizes["TAD66K"] and b-a == g-l and 0 <= g+l <= n,
                "Changed grades")
        record("A1", r["condition"], original=100*a/n, alternative=100*b/n,
               diff_pp=100*(g-l)/n, mae_old=before/n, mae_new=after/n,
               low=100*float(r["low"]), high=100*float(r["high"]))

    domains = tab.index("domain_pairs", lambda r:r["dataset"])
    for r in tab.rows("votes"):
        z, j, d, both = tab.counts(r, "neither joint_only domain_only both")
        n = z+j+d+both
        require(n == sizes["Aesthetic"]-(45 if r["rule"]=="integer_only" else 0),
                "Vote denominator")
        if r["rule"] == "original":
            require(tab.counts(domains["Aesthetic"], "neither joint_only expert_only both")
                    == [z,j,d,both], "Aesthetic accuracy pairs")
        record("A2", r["rule"], n=n, J=j+both, D=d+both, diff_pp=100*(j-d)/n,
               low=-100*float(r["raw_high"]), high=-100*float(r["raw_low"]))

    for r in tab.rows("ages7"):
        n, hit, err = tab.counts(r, "n correct sum_error")
        require(n == sizes["UTK"] and 0 <= hit <= n and err >= n-hit,
                "116 numeric candidates")
        record("B3", r["reading"], correct=hit, acc=100*hit/n, mae=err/n)

    pair = tab.index("domain_error", lambda r:r["dataset"])
    for r in tab.rows("ages3"):
        name = r["dataset"]
        j, total_j, d, total_d = tab.counts(r, "J_n J_sum D_n D_sum")
        n, ej, ed = tab.counts(pair[name], "paired joint_total expert_total")
        require([j,d] == tab.counts(domains[name], "joint_valid expert_valid"),
                "Valid ages")
        require(0 < n <= min(j,d) <= max(j,d) <= sizes[name] and
                j+d-n <= sizes[name] and ej <= total_j and ed <= total_d, name)
        record("E2", name, J_n=j, J_mae=total_j/j, D_n=d, D_mae=total_d/d,
               paired=(ej-ed)/n, low=-float(r["raw_high"]), high=-float(r["raw_low"]))

    for r in tab.rows("original"):
        record(r["table"], r["record"], **{r["field"]:r["printed"]})
    return results, sizes


def admissible(printed, n):
    """Closed interval at both exact ties, no float rounding."""
    x = Fraction(printed)
    half = Fraction(1, 2000)
    lower = (x-half)*n
    upper = (x+half)*n
    return max(0,-(-lower.numerator//lower.denominator)), upper.numerator//upper.denominator


def historical_checks(values, sizes):
    series = defaultdict(list)
    mismatch = Counter()
    cells = Counter()
    eyes = ("Eyepacs", "DeepDRiD", "APTOS")
    lo = hi = 0
    flags = []
    for (table, model, field), text in values.items():
        if table != "2":
            continue
        metric, d = field.split(".")
        if d == "Average":
            continue
        series[model, metric].append(Fraction(text))
        cells[metric] += 1
        left, right = admissible(text, sizes[d])
        if left > right:
            mismatch[metric] += 1
            flags.append(f"{model} {d} {metric} {text}")
        if metric == "ACC" and model == "Qwen2.5-VL-3B.Zero" and d in eyes:
            lo += left
            hi += right
        if model == "STORM-3B.Lite":
            require(text == values["B2", d, metric+".3B"], "Lite cross-reference")
    gap = []
    for (model, metric), v in series.items():
        ref = Fraction(values["2", model, metric+".Average"])
        require(len(v) == (11 if metric == "ACC" else 14), model)
        if abs(sum(v)/len(v)-ref) > Fraction(1,1000):
            gap.append(f"{model} {metric}")
    require(cells == {"ACC":132, "MAE":168} and mismatch == {"ACC":5,"MAE":10}
            and len(gap) == 4, "Historical check")
    base = tab.index("base_errors", lambda r:(r["model"],r["dataset"]))
    new = sum(int(base["3B",d]["correct"]) for d in eyes)
    n = sum(sizes[d] for d in eyes)
    require((lo,hi,new,n) == (389,392,447,4293), "Retinal example")
    return flags, gap, (lo,hi,new,n)


def verify(verbose=False):
    values, sizes = calculate()
    matched = set()
    kinds = Counter()
    with (HERE/"additional.csv").open(newline="",encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            key = r["table"],r["record"],r["field"]
            require(key in values and key not in matched, str(key))
            matched.add(key)
            number = values[key]
            text = r["printed"]
            if key[0] in ("2","B2"):
                ok = text == number
                kinds["historical"] += 1
            else:
                tolerance = (0.5*10**-len(text.split(".")[1])+1e-12 if "." in text else 0)
                ok = abs(number-float(text)) <= tolerance
                kinds["bounds" if key[2] in ("low","high") else "counts and points"] += 1
            require(ok, f"{key} line {r['source_line']}: expected {text}, got {number}")
    require(matched == set(values) and kinds == {"counts and points":177,
            "historical":374, "bounds":28}, "Additional reference coverage")
    flags, gap, (lo,hi,new,n) = historical_checks(values,sizes)
    print("PASS 177 counts and point estimates, 28 stored endpoints, 374 transcriptions")
    print("Original reporting diagnostics, conditional on full denominators and one rounding:")
    print("  ACC: 5/132 off grid. MAE: 10/168 off grid if errors are integers.")
    print("  Four reported averages differ by more than 0.001 from their displayed means.")
    print(f"  Retinal sets: original scores imply {lo}-{hi} correct. Separate frozen 3B: {new}/{n}.")
    if verbose:
        print("Individual entries outside the conditional grid:")
        for flag in flags:
            print(" ",flag)
        print("Averages differing by more than 0.001:")
        for g in gap:
            print(" ",g)


if __name__ == "__main__":
    tab.verify_hashes()
    verify(True)

