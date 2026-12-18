"""95% image bootstrap intervals for the six conditions, domain comparison and minority classes."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tables as tab


def rng42():
    return np.random.Generator(np.random.PCG64(42))


def endpoints(x):
    tab.require(np.isfinite(x).all(), "Non-finite bootstrap statistic")
    return np.quantile(x, [0.025, 0.975], method="linear").tolist()


def six(redraw, sizes):
    names = sorted(sizes)
    if redraw:
        rng = rng42()
        freq = tab.index("correct_patterns", lambda r: (r["dataset"], int(r["code"])))
        bits = (np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1
        sim = {}
        for d in names:
            n = sizes[d]
            p = np.array([int(freq[d, i]["count"]) for i in range(64)]) / n
            sim[d] = rng.multinomial(n, p, size=20000) @ bits
    else:
        with np.load(tab.DATA / "counts.npz", allow_pickle=False) as data:
            tab.require(sorted(data.files) == names, "Saved counts dataset list")
            sim = {d: data[d] for d in names}
    for d, values in sim.items():
        tab.require(values.shape == (20000, 6) and np.issubdtype(values.dtype, np.integer)
                    and values.min() >= 0 and values.max() <= sizes[d], "Saved counts " + d)
    micro = sum(sim.values()) * 100.0 / sum(sizes.values())
    macro = sum(sim[d] / sizes[d] for d in names) * 100.0 / len(names)
    out = {}
    for weight, values in (("micro", micro), ("macro", macro)):
        n, t, m = (values[:, 1::2] - values[:, ::2]).T
        for contrast, draws in zip((*tab.ENCODINGS, "text_minus_numeric",
                                    "mixed_minus_numeric", "text_minus_mixed"),
                                   (n, t, m, t - n, m - n, t - m)):
            out[contrast + "." + weight] = endpoints(draws)
    return out


def minority(redraw):
    records = tab.rows("minority_pairs")
    out = {}
    for style in tab.ENCODINGS:
        if redraw:
            rng = rng42()
            by_ds = {}
            total = np.zeros(20000)
            support = 0
            group = sorted((r for r in records if r["style"] == style),
                           key=lambda r: (r["dataset"], int(r["label"])))
            for r in group:
                counts = np.array(tab.counts(r, "neither D_only G_only both"))
                n = counts.sum()
                w = rng.multinomial(n, counts / n, size=20000)
                diff = w[:, 2] - w[:, 1]
                total += diff
                support += n
                by_ds.setdefault(r["dataset"], []).append(diff / n)
            tab.require((len(group), len(by_ds), support) == (67, 9, 10424), "Minority support")
            recall = np.mean([np.mean(x, axis=0) for x in by_ds.values()], axis=0) * 100
            image = total * 100 / support
        else:
            with np.load(tab.DATA / "minority.npz", allow_pickle=False) as saved:
                a = saved[style]
            tab.require(a.shape == (20000, 2) and np.max(np.abs(a)) <= 100, "Minority draws")
            recall, image = a.T
        out[style + ".recall"] = endpoints(recall)
        out[style + ".image"] = endpoints(image)
    return out


def by_domain(split, sizes, redraw):
    # Original draws used domain minus joint. Reverse only after drawing.
    rng = rng42()
    draws = {}
    if not redraw:
        with np.load(tab.DATA / "domains.npz", allow_pickle=False) as source:
            saved = {d: source[d] for d in source.files}
    for r in tab.rows("domain_pairs"):
        d = r["dataset"]
        j, e, b, z = tab.counts(r, "joint_only expert_only both neither")
        count = np.array([j, b + z, e])
        mask = count > 0
        n = sizes[d]
        if redraw:
            samples = rng.multinomial(n, count[mask] / n, size=2000)
            diff = samples @ np.array([-1, 0, 1])[mask]
        else:
            diff = saved[d]
        tab.require(diff.shape == (2000,) and np.max(np.abs(diff)) <= n, d + " domain counts")
        draws[d] = diff / n
    out = {}
    for scope in ("all", "FAE", "IAA", "IQA", "DR", "source", "transfer"):
        ds = [d for d in draws if scope in ("all", split[d]["domain"], split[d]["split"])]
        ns = np.array([sizes[d] for d in ds])
        stacked = np.stack([draws[d] for d in ds])
        for weight, w in (("micro", ns / ns.sum()), ("macro", np.ones(len(ds)) / len(ds))):
            out[scope + "." + weight] = endpoints(-100 * (w @ stacked))
    detail = {d: endpoints(-100*x) for d, x in draws.items()}
    return out, detail


def timing():
    # Saved sums of latency differences, in ns, for 20,000 paired resamples.
    n = int(tab.rows("matched")[0]["n"])
    with np.load(tab.DATA / "timing.npz", allow_pickle=False) as source:
        for s in source.files:
            tab.require(source[s].shape == (20000,), "Timing draws " + s)
        return {s: endpoints(source[s]/n/1e6) for s in source.files}


def menu(sizes, redraw):
    total = sum(sizes[d] for d in tab.QUALITY)
    out = {}
    if redraw:
        # In the original script B-A and C-A used successive draws.
        # Each contrast shares draws across its three metrics.
        rng = rng42()
        columns = []
        for name in "BC":
            pooled = np.zeros((2000, 3), dtype=np.int64)
            for d in tab.QUALITY:
                triples = []
                for r in tab.rows("menu_counts"):
                    if r["dataset"] == d:
                        y, a, b, m = tab.counts(r, "target A " + name + " n")
                        t = ((b == y) - (a == y), abs(b-y) - abs(a-y), int(b != a))
                        triples.extend([t] * m)
                values, cnt = np.unique(triples, axis=0, return_counts=True)
                tab.require(cnt.sum() == sizes[d], d + " menu support")
                pooled += rng.multinomial(sizes[d], cnt / sizes[d], size=2000) @ values
            columns.append(pooled[:, [2, 0, 1]])
        draws = np.column_stack(columns)
    else:
        cols = [m + "_minus_A_" + q for m in "BC"
                for q in ("changed", "net_correct", "delta_abs_error")]
        draws = np.array([tab.counts(r, " ".join(cols)) for r in tab.rows("menu_draws")])
    tab.require(draws.shape == (2000, 6), "Menu resamples")
    for j, alt in enumerate("BC"):
        for i, name in enumerate(["switch", "accuracy", "mae"]):
            scale = 1 if i == 2 else 100
            out[alt+"-A."+name] = endpoints(draws[:, j*3+i] * scale / total)
    return out


def calculate(redraw=False):
    split = tab.index("split", lambda r: r["dataset"])
    sizes = {ds: int(r["test_n"]) for ds, r in split.items()}
    groups, detail = by_domain(split, sizes, redraw)
    return {"3": six(redraw, sizes), "4": groups, "C5": minority(redraw), "E1": detail,
            "B1": timing(), "9": menu(sizes, redraw)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redraw", action="store_true",
                        help="resample tables 3, 4, E1, C5 and 9 from counts")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    tab.verify_hashes()
    tab.calculate()
    report = calculate(args.redraw)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print("# STORM · 95% paired bootstrap intervals\n")
        print("B1 uses saved draws in milliseconds. In Table 9 switch rates are percentages "
              "and MAE differences are in grades. All other differences are in percentage points. "
              "Tables 3, 4, E1, C5 and 9 use "
              + ("fresh draws." if args.redraw else "saved draws.") + "\n")
        print("| Table | Contrast and weight | Lower | Upper |")
        print("|---|---|---:|---:|")
        for table, block in report.items():
            for name, (lo, hi) in block.items():
                print(f"| {table} | {name} | {lo:+.6f} | {hi:+.6f} |")

