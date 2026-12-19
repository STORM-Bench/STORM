"""Paired MOS comparison with fresh ranks on every bootstrap sample."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from audit.grid import midranks
from prepare import META

MAIN = {'AVA':1974,'TAD66K':14076,'Aesthetic':1370,'SPAQ':459,'KonIQ':593,'ChallengeDB':233}


def keyed(path, fields):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ['dataset','item_key',*fields]:
            raise ValueError('Wrong column names or order')
        for r in rows:
            k = r['dataset'],r['item_key']
            if None in r or k[0] not in MAIN or not k[1] or k in result:
                raise ValueError('Unknown dataset, missing key or duplicate')
            vals = [float(r[x]) for x in fields]
            if not all(map(math.isfinite, vals)):
                raise ValueError('Nonfinite input')
            result[k] = vals
    return result


def align(reference, storm, qalign):
    ref = keyed(reference,['mos','main','rgb_match'])
    a = keyed(storm,['storm','storm_mirror'])
    b = keyed(qalign,['qalign','qalign_mirror'])
    if not ref or ref.keys() != a.keys() or ref.keys() != b.keys():
        raise ValueError('Require the same nonempty key set')
    grouped = {ds:[] for ds in MAIN}
    for k,(mos,main,match) in ref.items():
        if main not in (0,1) or match not in (0,1):
            raise ValueError('Expected binary scope flags')
        if not all(0<=x<=4 for x in a[k]) or not all(0<=x<=1 for x in b[k]):
            raise ValueError('Score outside its native scale')
        grouped[k[0]].append((mos,*a[k],*b[k],main,match))
    return grouped


def correlations(x):
    m,s,t,q,u = x.T
    a = np.stack([m,s,q,(s+t)/2,(q+u)/2])
    def corr(values):
        z = values-values.mean(axis=1, keepdims=True)
        z[np.ptp(values,axis=1)==0] = 0
        norms = np.sqrt((z*z).sum(axis=1))
        with np.errstate(invalid='ignore',divide='ignore'):
            return (z[1:] @ z[0])/(norms[0]*norms[1:])
    return np.stack([corr(midranks(a,np)),corr(a)],axis=-1).reshape(2,2,2)


def compare(x, seed, draws):
    if not len(x):
        raise ValueError('Empty comparison scope')
    rng = np.random.Generator(np.random.PCG64(seed))
    diff = np.empty((draws,2,2))
    for i in range(draws):
        y = correlations(x[rng.integers(len(x), size=len(x))])
        diff[i] = y[:,0]-y[:,1]
    return correlations(x),diff


def report(point, diff, n):
    def value(v):
        return float(v) if np.isfinite(v) else None
    out = {'n':int(n)}
    for j,view in enumerate(('single','two_view')):
        out[view] = {}
        for k,metric in enumerate(('SRCC','PLCC')):
            boot = diff[:,j,k]
            good = boot[np.isfinite(boot)]
            x,y = point[j,:,k]
            out[view][metric] = dict(storm=value(x),qalign=value(y),delta=value(x-y),
                undefined=len(boot)-len(good),
                ci95=np.quantile(good,[.025,.975]).tolist() if len(good) and np.isfinite(x-y) else None)
    return out


def analyze(groups, local=False, draws=2000):
    report_all = {}
    streams = iter(np.random.SeedSequence(42).spawn(2*len(MAIN)+4))
    for clean in (False,True):
        points, diffs, results = [],[],{}
        for ds,expected in MAIN.items():
            x = np.asarray(groups[ds],dtype=float)
            if not len(x):
                raise ValueError('Need six datasets')
            select = x[:,5]==1
            if not local and (len(x)!=META['counts'][ds]['test'] or select.sum()!=expected):
                raise ValueError('Mismatched complete or primary count for '+ds)
            if clean:
                select &= x[:,6]==0
            p,b = compare(x[select,:5],next(streams),draws)
            points.append(p)
            diffs.append(b)
            results[ds] = report(p,b,select.sum())
        n = sum(r['n'] for r in results.values())
        if clean and not local and any(results[k]['n'] != v-{'SPAQ':20,'TAD66K':2}.get(k,0) for k,v in MAIN.items()):
            raise ValueError('Unexpected main-scope RGB exclusions')
        results['equal_dataset'] = report(np.mean(points,axis=0),np.mean(diffs,axis=0),n)
        report_all['main_no_rgb' if clean else 'main'] = results
    extra = {}
    for ds in ('AVA','SPAQ','KonIQ'):
        x = np.asarray(groups[ds],dtype=float)
        for scope,subset in [('complete',x),('complete_no_rgb',x[x[:,6]==0])]:
            if scope.endswith('no_rgb') and ds!='SPAQ':
                continue
            if not local and ds=='SPAQ' and scope.endswith('no_rgb') and len(subset)!=2123:
                raise ValueError('Unexpected SPAQ exclusions')
            p,b = compare(subset[:,:5],next(streams),draws)
            extra[ds+'_'+scope] = report(p,b,len(subset))
    report_all['additional'] = extra
    return report_all


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('reference','storm','qalign'):
        p.add_argument(name,type=Path)
    p.add_argument('--local',action='store_true',help='Allow different set sizes')
    a = p.parse_args()
    result = analyze(align(a.reference,a.storm,a.qalign),a.local)
    print(json.dumps(dict(local=a.local,draws=2000,summary=result),indent=2,allow_nan=False))
