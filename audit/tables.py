"""Recalculate selected STORM tables from anonymous counts and sufficient statistics."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, sqrt
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ENCODINGS = ("numeric", "text", "mixed")
MODELS = tuple(f"{a}_{b}" for b in ENCODINGS for a in ("direct", "coarse"))
QUALITY = ("SPAQ", "ChallengeDB", "KonIQ")
ALL = "all"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts(row, keys):
    return [int(row[k]) for k in keys.split()]


def index(name, key):
    records = rows(name)
    out = {key(r): r for r in records}
    require(len(out) == len(records), "Duplicate key in " + name)
    return out


def verify_hashes():
    entries = (HERE / "SHA256SUMS").read_text().splitlines()
    for entry in entries:
        digest, filename = entry.split("  ", 1)
        path = (HERE / filename).resolve()
        require(HERE in path.parents, "Invalid file name")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                "Checksum mismatch for " + filename)


def register(tables, name, headings, values):
    fields = headings.split()
    values = list(values)
    require(name not in tables and values, name)
    require(all(len(r) == len(fields) for r in values), name + " row length")
    tables[name] = [dict(zip(fields, r)) for r in values]


def classes_and_accuracy(tables, split, sizes):
    """Each bit pattern counts images answered correctly by a subset of six models."""
    pats = index("correct_patterns", lambda r: (r["dataset"], int(r["code"])))
    require(len(pats) == 64 * len(split), "Missing patterns")
    hits = {}
    by_class = defaultdict(list)
    for r in rows("labels"):
        by_class[r["dataset"]].append(r)
    for ds, n in sizes.items():
        freq = [int(pats[ds, j]["count"]) for j in range(64)]
        require(sum(freq) == n and min(freq) >= 0, ds + " pattern total")
        classes = by_class[ds]
        require(sum(int(x["train"]) for x in classes) == int(split[ds]["train_n"]),
                ds + " training total")
        require(sum(int(x["test"]) for x in classes) == n, ds + " label total")
        require(len({x["label"] for x in classes}) == len(classes), ds + " labels")
        for j, m in enumerate(MODELS):
            h = sum(c for k, c in enumerate(freq) if k & (32 >> j))
            require(h == sum(int(x[m]) for x in classes), ds + " hits " + m)
            hits[ds, m] = h

    def accuracy(datasets, m):
        micro = sum(hits[d, m] for d in datasets) / sum(sizes[d] for d in datasets)
        macro = mean(hits[d, m] / sizes[d] for d in datasets)
        return [100 * micro, 100 * macro]

    source = [d for d in split if split[d]["split"] == "source"]
    transfer = [d for d in split if split[d]["split"] == "transfer"]
    hold = "HistoricalColor"
    valid = index("validity", lambda r: (r["dataset"], r["cell"]))
    invalid = {k: counts(v, "explicit_outside_fine other_invalid_fine")
               for k, v in valid.items()}
    nv = {k: sizes[k[0]] - sum(v) for k, v in invalid.items()}
    require(all(hits[k] <= nv[k] <= sizes[k[0]] for k in hits), "Invalid counts")
    require(all(sum(invalid[d, m]) == 0 for d in source for m in MODELS),
            "Training sources have invalid responses")
    support, minority = {}, {}
    for d in source:
        positive = [int(x["train"]) for x in by_class[d] if int(x["train"]) > 0]
        mid = median(positive)
        # Compute the median BEFORE filtering on positive test support.
        minority[d] = [x for x in by_class[d]
                       if 0 < int(x["train"]) < mid and int(x["test"]) > 0]
        support[d] = [min(positive), mid, max(positive)]

    def recall(group, m):
        return 100 * mean(int(x[m]) / int(x["test"]) for x in group if int(x["test"]))

    main, exposure, consistency = [], [], []
    for m in MODELS:
        acc, macro = accuracy(split, m)
        rec = mean(recall(by_class[d], m) for d in split)
        rare = mean(recall(minority[d], m) for d in source)
        ranges, other = [sum(invalid[d, m][i] for d in split) for i in range(2)]
        main.append([m, acc, macro, rec, rare, ranges, other])
        exposure.append([m, *accuracy(source, m), *accuracy(transfer, m),
                         sum(nv[d, m] for d in transfer), 100 * hits[hold, m] / sizes[hold],
                         nv[hold, m]])
        if m.startswith("coarse"):
            readable = sum(int(valid[d, m]["joint_valid"]) for d in split)
            agree = sum(int(valid[d, m]["coarse_fine_consistent"]) for d in split)
            consistency.append([m, readable, readable - agree])
    register(tables, "3a", "model micro macro recall minority outside other", main)
    register(tables, "C3", "model source_micro source_macro transfer_micro transfer_macro"
             " transfer_valid HCI_acc HCI_valid", exposure)
    register(tables, "consistency", "model readable conflicts", consistency)
    changes = [[main[i+1][k] - main[i][k] for k in (1, 2)] for i in (0, 2, 4)]
    contrasts = [[ENCODINGS[i], *v] for i, v in enumerate(changes)]
    for a, b in ((1, 0), (2, 0), (1, 2)):
        contrasts.append([ENCODINGS[a] + "_minus_" + ENCODINGS[b],
                          *(changes[a][k] - changes[b][k] for k in (0, 1))])
    register(tables, "3b", "contrast micro_pp macro_pp", contrasts)

    def delta(datasets, i):
        return mean(100 * (hits[d, MODELS[i+1]] - hits[d, MODELS[i]]) / sizes[d]
                    for d in datasets)

    omitted = []
    for i, name in zip((0, 2, 4), ENCODINGS):
        for n in (1, 2):
            vals = [(delta([d for d in split if d not in omit], i), omit)
                    for omit in combinations(split, n)]
            pos = [("+".join(names)) for v, names in vals if v > 0]
            omitted.append([name, n, len(vals), min(vals)[0], max(vals)[0], ",".join(pos) or "-"])
    register(tables, "sensitivity", "format omitted trials min_pp max_pp positive_after_omitting",
             omitted)

    rare_rows = []
    for d in source:
        subset = minority[d]
        ds_n = sum(int(x["test"]) for x in subset)
        ds_delta = [recall(subset, MODELS[i+1]) - recall(subset, MODELS[i]) for i in (0, 2, 4)]
        rare_rows.append([d, *support[d], len(subset), ds_n, *ds_delta])
    register(tables, "C5a", "dataset min_train median_train max_train classes images"
             " numeric_pp text_pp mixed_pp", rare_rows)
    pooled = [x for d in source for x in minority[d]]
    ns = sum(int(x["test"]) for x in pooled)
    zeros = [x for x in pooled if all(int(x[m]) == 0 for m in MODELS)]
    register(tables, "minority_support", "classes images zero_hit_classes zero_hit_images",
             [[len(pooled), ns, len(zeros), sum(int(x["test"]) for x in zeros)]])
    rare_totals = []
    for j, i in enumerate((0, 2, 4)):
        dn, gn = [sum(int(x[m]) for x in pooled) for m in MODELS[i:i+2]]
        rare_totals.append([ENCODINGS[j], dn, gn, 100 * (gn - dn) / ns,
                            mean(line[6+j] for line in rare_rows)])
    register(tables, "C5b", "format direct group image_pp recall_pp", rare_totals)
    return hits, nv


def coverage(tables, sizes, hits, nv):
    paired = index("valid_pairs", lambda r: (r["dataset"], r["style"]))
    variables = ("both_valid D_correct_both C_correct_both D_only D_correct_only"
                 " C_only C_correct_only neither_valid")
    out = []
    for enc in ENCODINGS:
        cells = []
        for ds, n in sizes.items():
            vals = counts(paired[ds, enc], variables)
            b, dx, gx, d, dy, g, gy, z = vals
            require(n == b + d + g + z, "Bad pair partition " + ds)
            for arm, valid_n, correct in (("direct_", b+d, dx+dy), ("coarse_", b+g, gx+gy)):
                key = (ds, arm + enc)
                require((nv[key], hits[key]) == (valid_n, correct), "Bad margins " + str(key))
            cells.append(vals)
        out.append([enc, *map(sum, zip(*cells))])
    register(tables, "C4a", "format " + variables, out)
    p = index("numeric_pairs", lambda r: (r["event"], r["structure"]))
    output = []
    for check in ("utk_formal_outside", "utk_leading_outside", "all14_fine_invalid"):
        line = [check]
        for mode in ("direct", "coarse"):
            n, both, m = counts(p[check, mode], "numeric_only both mixed_only")
            line.extend((n, both, m))
            if check == "all14_fine_invalid":
                for style, v in (("numeric", n + both), ("mixed", m + both)):
                    require(v == sum(sizes[d] - nv[d, mode + "_" + style] for d in sizes),
                            "Paired flag counts disagree")
        output.append(line)
    register(tables, "C4b", "criterion D_N D_both D_M G_N G_both G_M", output)


def joint_and_domains(tables, split, sizes, hits, nv):
    pairs = index("domain_pairs", lambda x: x["dataset"])
    require(set(pairs) == {d for d in split if split[d]["split"] != "held_domain"},
            "The held-out domain has no matching domain model")
    metrics = {}
    for ds, row in pairs.items():
        j, e, b, z = counts(row, "joint_only expert_only both neither")
        key = ds, "coarse_mixed"
        require(j + e + b + z == sizes[ds] and hits[key] == j + b and
                nv[key] == int(row["joint_valid"]), "Joint control mismatch " + ds)
        metrics[ds] = j+b, e+b
    out = []
    for scope in (ALL, "FAE", "IAA", "IQA", "DR", "source", "transfer"):
        group = [d for d in pairs if scope in (ALL, split[d]["domain"], split[d]["split"])]
        n = sum(sizes[d] for d in group)
        micro = [100 * sum(metrics[d][j] for d in group) / n for j in (0, 1)]
        macro = [100 * mean(metrics[d][j] / sizes[d] for d in group) for j in (0, 1)]
        out.append([scope, n, *micro, micro[0]-micro[1], *macro, macro[0]-macro[1]])
    paired = index("domain_error", lambda x: x["dataset"])
    detail = []
    for ds, r in pairs.items():
        j, e = metrics[ds]
        n = sizes[ds]
        m, err_j, err_e = counts(paired[ds], "paired joint_total expert_total")
        nj, ne = counts(r, "joint_valid expert_valid")
        require(0 < m <= min(nj, ne) and m >= nj + ne - n, ds + " paired support")
        detail.append([ds, n, 100*j/n, 100*e/n, 100*(j-e)/n, m, err_j/m, err_e/m])
    register(tables, "E1", "dataset images J D diff_pp paired J_MAE D_MAE", detail)
    register(tables, "4", "group images joint_micro domain_micro diff_micro_pp"
             " joint_macro domain_macro diff_macro_pp", out)


def frozen(tables, split, sizes):
    details = index("base_errors", lambda r: (r["model"], r["dataset"]))
    out = []
    for model in ("3B", "7B"):
        parts = defaultdict(list)
        for ds, info in split.items():
            key = ds if ds in ("CACD", "UTK") else "retinal" if info["domain"] == "DR" else "rest"
            c, w, lo, hi, many, no = counts(details[model, ds],
                                             "correct valid_wrong below above ambiguous unparseable")
            require(sizes[ds] == c+w+lo+hi+many+no, "Base model partition " + ds)
            for group in (key, ALL):
                parts[group].append([sizes[ds], c, w, lo+hi, many, no])
        for group in ("CACD", "UTK", "retinal", "rest", ALL):
            out.append([model, group, *map(sum, zip(*parts[group]))])
    register(tables, "D1", "model group images correct valid_miss outside multiple unmatched", out)


def age(tables, sizes):
    records = index("age", lambda r: (r["strategy"], int(r["K"])))
    policies = ["direct", "single_call_coarse_fine", "crd"]
    levels = [8, 16, 32, 64, 116]
    n = sizes["UTK"]
    register(tables, "5a", "strategy K8 K16 K32 K64 K116",
             [[m, *(100*int(records[m, k]["correct"])/n for k in levels)] for m in policies])
    costs = []
    for m in policies + ["age"]:
        r = records[m, 116]
        total, valid, correct, error, calls, inp = counts(
            r, "n valid correct total_year_error calls input_tokens")
        require(n == total and 0 < valid <= total and 0 <= correct <= valid, m)
        output = int(r["output_tokens"]) / n if r["output_tokens"] else None
        latency = float(r["elapsed_ms"]) / n if r["elapsed_ms"] else None
        costs.append([m, valid, 100*correct/n, error/valid, calls/n, inp/n, output, latency])
    matched = []
    inputs, baseline = {}, {}
    for r in rows("matched"):
        k, total, valid, correct, inp, out, ns = counts(
            r, "K n valid correct input_tokens output_tokens elapsed_ns")
        require(total == n and 0 <= correct <= valid <= n, "Matched UTK totals")
        if r["response"] == "D":
            baseline[k] = ns
            inputs[k] = inp
            diff = None
        else:
            require(r["response"] == "G" and inputs[k] == inp, "Input token mismatch")
            diff = (ns-baseline[k]) / n / 1e6
        matched.append([str(k)+r["response"], inp/n, out/n, valid, 100*correct/n,
                        ns/n/1e6, diff])
    register(tables, "B1", "condition input output valid accuracy ms diff_ms", matched)
    register(tables, "5b", "strategy valid accuracy MAE calls input output ms", costs)


def specialists(tables, sizes, hits, nv):
    histogram, training = defaultdict(Counter), {}
    for row in rows("errors"):
        key = row["dataset"], row["model"]
        training[key] = int(row["train_n"])
        histogram[key][int(row["absolute_error"])] += int(row["count"])
    output = []
    for key, counts_by_distance in histogram.items():
        ds, mod = key
        total = sum(counts_by_distance.values())
        valid = total - counts_by_distance[-1]
        require(total == sizes[ds] and valid > 0, "Specialist totals")
        if mod == "coarse_mixed":
            require(valid == nv[key] and counts_by_distance[0] == hits[key], "Joint mismatch")
        error = sum(k*freq for k, freq in counts_by_distance.items() if k >= 0)
        output.append([ds, mod, training[key], total, valid, 100*counts_by_distance[0]/total,
                       error/valid])
    register(tables, "6", "dataset model train test valid accuracy MAE", output)


def correlations(tables, sizes):
    def corr(r, prefix):
        xx, xy, yy = [float(r[prefix+"_"+k]) for k in ("xx", "xy", "yy")]
        require(xx > 0 and yy > 0, "Constant score")
        return xy / sqrt(xx * yy)

    align = defaultdict(list)
    for r in rows("products"):
        number = "8" if r["dataset"] in QUALITY else "7"
        align[number].append([r["dataset"], r["scope"], r["model"], int(r["n"]),
                              corr(r, "rank"), corr(r, "cen")])
    for number in ("7", "8"):
        register(tables, number, "dataset scope model n SRCC PLCC", align[number])
    output = []
    for r in rows("grades"):
        n = sizes[r["dataset"]]
        freq = counts(r, "n0 n1 n2 n3 n4")
        require(sum(freq) == n, "Grade counts")
        # Remove equal-MOS pairs from the denominator and from grade ties.
        pairs = comb(n, 2) - int(r["same_mos"])
        tied = sum(comb(k, 2) for k in freq) - int(r["same_both"])
        reversed_count = int(r["reversals"])
        require(0 <= tied <= pairs - reversed_count, "Rating pair counts")
        output.append([r["dataset"], r["scheme"], n, pairs, 100*tied/pairs,
                       100*reversed_count/pairs, corr(r, "rank")])
    register(tables, "A3", "dataset rule n unequal_MOS tied_pct reversed_pct SRCC", output)


def wording(tables, sizes):
    cm = index("iqa_confusion", lambda r: (r["dataset"], r["condition"], int(r["target"])))
    totals = Counter()
    transitions = Counter()
    for r in rows("menu_counts"):
        t, n = counts(r, "target n")
        require(r["dataset"] in QUALITY and 0 <= t <= 4 and n > 0, "Joint menu counts")
        for name in "ABC":
            p = int(r[name])
            require(0 <= p <= 4, "Invalid menu prediction")
            totals[r["dataset"], name, t, p] += n
            totals["all", name, t, p] += n
            if name != "A":
                transitions[r["dataset"], name+"-A", int(r["A"]), p] += n
    for (ds, name, t), row in cm.items():
        require(all(totals[ds, name, t, p] == int(row[f"pred_{p}"]) for p in range(5)),
                "Menu confusion matrix " + ds)
    expected = Counter({(r["dataset"], r["contrast"], int(r["base_pred"]), int(r["alt_pred"])):
                        int(r["n"]) for r in rows("iqa_switches")})
    require(transitions == expected, "Inconsistent switch margins")
    total = sum(sizes[d] for d in QUALITY)
    report, metrics = [], {}
    for condition in "ABC":
        hits, top, err = [], 0, 0
        for ds in QUALITY:
            mat = [counts(cm[ds, condition, t], "pred_0 pred_1 pred_2 pred_3 pred_4")
                   for t in range(5)]
            require(sum(map(sum, mat)) == sizes[ds], "Quality totals")
            hits.append(sum(mat[j][j] for j in range(5)))
            err += sum(abs(t-p) * mat[t][p] for t in range(5) for p in range(5))
            top += mat[4][4]
        acc, mae = 100*sum(hits)/total, err/total
        metrics[condition] = (acc, mae)
        report.append([condition, *(100*k/sizes[d] for k, d in zip(hits, QUALITY)), acc, mae, top])
    register(tables, "9a", "menu SPAQ ChallengeDB KonIQ pooled MAE top_hits", report)

    changes = []
    for alt in "BC":
        delta = Counter()
        for r in rows("iqa_switches"):
            if r["contrast"] == alt+"-A":
                delta[int(r["alt_pred"])-int(r["base_pred"])] += int(r["n"])
        require(sum(delta.values()) == total, "Switch total")
        up = sum(delta[k] for k in delta if k > 0)
        changed = total - delta[0]
        changes.append([alt+"-A", changed, up, changed-up, 100*changed/total,
                        metrics[alt][0]-metrics["A"][0], metrics[alt][1]-metrics["A"][1]])
    register(tables, "9b", "contrast changed up down switch_pct delta_pp delta_MAE", changes)


def calculate():
    split = index("split", lambda r: r["dataset"])
    sizes = {ds: int(r["test_n"]) for ds, r in split.items()}
    require(len(split) == 14 and sum(sizes.values()) == 80382, "Fixed test membership")
    require(sum(int(x["train_n"]) for x in split.values()) == 123179, "Lite size")
    tables = {}
    hits, nv = classes_and_accuracy(tables, split, sizes)
    coverage(tables, sizes, hits, nv)
    joint_and_domains(tables, split, sizes, hits, nv)
    frozen(tables, split, sizes)
    age(tables, sizes)
    specialists(tables, sizes, hits, nv)
    correlations(tables, sizes)
    wording(tables, sizes)
    return tables


def display(x):
    if x is None:
        return "—"
    return f"{x:.5f}" if isinstance(x, float) else str(x)


def markdown(results):
    print("# STORM · historical aggregate replay\n")
    print("Accuracy and recall use percent. Differences use percentage points unless the column "
          "names an error unit. The input counts describe the fixed splits. "
          "All estimates below are arithmetic checks of saved results.\n")
    for tag, group in results.items():
        print("## " + tag + "\n")
        print("| " + " | ".join(group[0]) + " |")
        print("|" + "---|" * len(group[0]))
        for row in group:
            print("| " + " | ".join(map(display, row.values())) + " |")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print unrounded point estimates")
    args = parser.parse_args()
    verify_hashes()
    result = calculate()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        markdown(result)


