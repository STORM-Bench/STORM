"""Check the five-point Q-Align comparison in Tables 7 and 8 offline."""
import argparse
import csv
import math
from bisect import bisect_right
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCOPES = {
    "AVA": ("common", 1974),
    "TAD66K": ("full", 14076),
    "Aesthetic": ("full", 1370),
    "SPAQ": ("unlisted", 459),
    "ChallengeDB": ("unlisted", 233),
    "KonIQ": ("unlisted", 593),
}
CUTS = (0.125, 0.375, 0.625, 0.875)
FIELDS = "srcc plcc delta_srcc lo_srcc hi_srcc delta_plcc lo_plcc hi_plcc".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quantize(score):
    """Round a continuous score to the nearest grid point. Half steps go up."""
    require(0.0 <= score <= 1.0, "Q-Align score outside [0,1]")
    return bisect_right(CUTS, score) / 4.0


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(key not in result, "Duplicate group " + str(key))
        result[key] = row
    return result


def correlations(row):
    out = []
    for prefix in ("rank_", "cen_"):
        xx, xy, yy = (float(row[prefix + k]) for k in ("xx", "xy", "yy"))
        require(xx > 0 and yy > 0, "Undefined correlation")
        value = xy / math.sqrt(xx * yy)
        require(math.isfinite(value) and abs(value) <= 1 + 1e-12, "Invalid products")
        out.append(value)
    return out


def bounds(row):
    """Linear quantiles from the two pairs of neighboring order statistics."""
    n = int(row["draws"])
    values = [float(row["v" + k]) for k in ("49", "50", "1949", "1950")]
    require(n == 2000 and all(-2 <= v <= 2 for v in values)
            and values == sorted(values), "Invalid bootstrap summary")
    out = []
    for p, a, b in ((0.025, *values[:2]), (0.975, *values[2:])):
        h = (n - 1) * p
        out.append(a + (h - math.floor(h)) * (b - a))
    return out


def verify():
    for j, cut in enumerate(CUTS):
        require(quantize(math.nextafter(cut, 0)) == j / 4, "Below a half step")
        require(quantize(cut) == (j + 1) / 4, "At a half step")
        require(quantize(math.nextafter(cut, 1)) == (j + 1) / 4, "Above a half step")
    require(quantize(0) == 0 and quantize(1) == 1, "Endpoints")
    orig = index(read("data/products.csv"), ["dataset", "scope", "model"])
    grids = index(read("data/grid_products.csv"), ["dataset", "scope"])
    tails = index(read("data/grid_intervals.csv"), ["dataset", "scope", "metric"])
    refs = index(read("grid_reference.csv"), ["dataset", "scope"])
    expected = {(k, scope) for k, (scope, _) in SCOPES.items()}
    require(set(grids) == set(refs) == expected, "Unexpected dataset scopes")
    require(set(tails) == {(*k, m) for k in expected for m in ("SRCC", "PLCC")},
            "Unexpected interval scopes")
    results = {}
    for ds, (scope, n) in SCOPES.items():
        key = (ds, scope)
        q = "qalign_iqa" if scope == "unlisted" else "qalign_aesthetic"
        c, g, j = orig[(*key, q)], grids[key], orig[(*key, "coarse_mixed")]
        require(g["model"] == "qalign_grid", ds + " score type")
        for row in (c, g, j):
            require(int(row["n"]) == n, ds + " sample count")
            for field in ("rank_xx", "cen_xx"):
                require(math.isclose(float(c[field]), float(row[field]), rel_tol=1e-10),
                        ds + " MOS sum of squares")
        continuous, grid, joint = map(correlations, (c, g, j))
        values = list(grid)
        for i, metric in enumerate(("SRCC", "PLCC")):
            values.extend([grid[i] - joint[i], *bounds(tails[(*key, metric)])])
        for field, value in zip(FIELDS, values):
            require(format(value, ".4f") == refs[key][field],
                    f"{ds} {scope} {field} disagrees with the printed entry")
        results[ds] = (continuous, grid, joint, values)
    print("Tables 7 and 8, lower panels: 48 entries verified across six scopes.")
    return results


def midranks(x, np):
    """Average ranks within each vector on the last axis. Ranks start at one."""
    order = x.argsort(axis=-1, kind="stable")
    s = np.take_along_axis(x, order, axis=-1)
    change = s[..., 1:] != s[..., :-1]
    edge = np.ones(s[..., :1].shape, dtype=bool)
    pos = np.arange(1, x.shape[-1] + 1)
    start = np.where(np.concatenate((edge, change), axis=-1), pos, 0)
    stop = np.where(np.concatenate((change, edge), axis=-1), pos, pos[-1])
    first = np.maximum.accumulate(start, axis=-1)
    last = np.minimum.accumulate(stop[..., ::-1], axis=-1)[..., ::-1]
    r = np.empty_like(s, dtype=float)
    np.put_along_axis(r, order, (first + last) / 2.0, axis=-1)
    return r


def coefficients(x, np):
    # x has dimensions batch, variable, image. The first variable is MOS.
    def corr(a):
        z = a - a.mean(axis=-1, keepdims=True)
        norm = np.sqrt((z * z).sum(axis=-1))
        require((norm > 0).all(), "Constant score vector in point estimate or draw")
        return (z[:, :1] * z[:, 1:]).sum(axis=-1) / (norm[:, :1] * norm[:, 1:])
    return np.stack((corr(midranks(x, np)), corr(x)), axis=1)


def replay(path, reference):
    """Optional. Recompute points and resample private aligned scores locally."""
    import numpy as np

    groups = {d: [] for d in SCOPES}
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == ["dataset", "scope", "mos", "qalign", "joint"],
                "Expected dataset,scope,mos,qalign,joint")
        for row in reader:
            ds = row["dataset"]
            require(ds in SCOPES and row["scope"] == SCOPES[ds][0], "Unexpected group")
            mos, q, j = map(float, (row["mos"], row["qalign"], row["joint"]))
            require(math.isfinite(mos) and j in range(5), "Invalid MOS or grade")
            groups[ds].append((mos, q, quantize(q), j))
    for ds, rows in groups.items():
        n = SCOPES[ds][1]
        require(len(rows) == n, ds + " row count")
        x = np.array(rows, dtype=float)
        point = coefficients(x.T[None, ...], np)[0]
        require(np.allclose(point.T, reference[ds][:3], atol=1e-9, rtol=0),
                ds + " private point estimates disagree with the aggregates")
        rng = np.random.Generator(np.random.PCG64(42))
        draws = []
        for _ in range(100):
            idx = rng.integers(n, size=(20, n))
            draws.append(coefficients(x[idx].transpose(0, 2, 1), np))
        draws = np.concatenate(draws)
        print(ds, n, "images. All six correlations agree.")
        for label, a, b in (("grid - joint", 1, 2), ("continuous - joint", 0, 2),
                            ("continuous - grid", 0, 1)):
            ci = np.quantile(draws[:, :, a] - draws[:, :, b], [0.025, 0.975], axis=0,
                             method="linear")
            for m, name in enumerate(("SRCC", "PLCC")):
                lo, hi = ci[:, m]
                print(f"  {label} {name} {point[m,a]-point[m,b]:.5f} [{lo:.5f}, {hi:.5f}]")
                if a == 1:
                    saved = reference[ds][3][3 + 3*m:5 + 3*m]
                    require(np.allclose([lo, hi], saved, atol=1e-9, rtol=0),
                            ds + " interval differs. Check image order and score precision.")
    print("Replayed all 24 five-point interval endpoints from private scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", help="Optional private aligned CSV. See README.")
    args = parser.parse_args()
    results = verify()
    if args.scores:
        replay(args.scores, results)
