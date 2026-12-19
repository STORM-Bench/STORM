"""Second minus first. Independent dataset streams and within-image paired draws."""
from collections import Counter, defaultdict

from protocol import parse


def intervals(truth, a, b, draws=2000):
    import numpy as np
    if set(truth) != set(a) or set(a) != set(b) or not truth:
        raise ValueError('Expected identical nonempty evaluation sets')
    groups = defaultdict(Counter)
    for k, row in truth.items():
        ds = k[0]
        y = row['target']
        x, z = (parse(ds, run[k]['cell'], run[k]['raw'])[0] for run in (a,b))
        common = x is not None and z is not None
        groups[ds][(int(z == y)-int(x == y), int(common),
                    abs(z-y)-abs(x-y) if common else 0)] += 1

    def limits(v):
        return np.quantile(v, [.025, .975], method='linear').tolist() if len(v) else None

    datasets = {}
    micro, macro = np.zeros((2, draws))
    streams = np.random.SeedSequence(42).spawn(len(groups))
    for ds, seed in zip(sorted(groups), streams):
        table = groups[ds]
        n = table.total()
        keys = sorted(table)
        probs = np.array([table[k] for k in keys])/n
        rng = np.random.Generator(np.random.PCG64(seed))
        net, valid, error = (rng.multinomial(n, probs, size=draws) @ np.array(keys)).T
        ok = valid > 0
        datasets[ds] = dict(acc_pp=limits(100*net/n), mae=limits(error[ok]/valid[ok]),
                            undefined_mae=int((~ok).sum()))
        micro += net
        macro += net/n
    return dict(draws=draws, by_dataset=datasets, micro_pp=limits(100*micro/len(truth)),
                macro_pp=limits(100*macro/len(groups)))
