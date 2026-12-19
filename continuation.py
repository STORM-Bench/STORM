"""Construct a scoring-model continuation from a private, preordered draw list."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from prepare import check, item_key, manifest, sha
from protocol import protocol, response, spec

BOUNDS = {'SPAQ': (2.,96.), 'ChallengeDB': (3.42,91.0780487804878), 'TAD66K': (1.58,9.3)}
QUOTA = {'AVA': 192, 'SPAQ': 24, 'ChallengeDB': 8, 'TAD66K': 8, 'other': 24}
OTHER = {'Eyepacs','DeepDRiD','Adience','CACD','Morph'}


def project(x):
    if not math.isfinite(x):
        raise ValueError('Nonfinite projection')
    x = max(0., min(4., x))
    return [max(0., 1.-abs(i-x)) for i in range(5)]


def soft(ds, votes, mos, bounds=BOUNDS):
    if ds == 'AVA':
        counts = list(map(int, votes.split()))
        if len(counts) != 10 or min(counts) < 0 or not sum(counts):
            raise ValueError('Expected ten nonnegative vote counts with positive total')
        parts = [project(4*r/9) for r in range(10)]
        return [sum(n*p[i] for n,p in zip(counts,parts))/sum(counts) for i in range(5)]
    if ds in bounds:
        a,b = bounds[ds]
        if not a <= float(mos) <= b:
            raise ValueError('Outside training source bounds')
        return project(5*(float(mos)-a)/(b-a)-.5)
    if ds not in OTHER:
        raise ValueError('Unexpected replay source')
    return None


def digit_ids(tokenizer):
    digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(5)]
    if any(len(t) != 1 for t in digits) or len({t[0] for t in digits}) != 5:
        raise ValueError('Expected five distinct single-token digits')
    return [t[0] for t in digits]


def rate(step):
    return 2e-6 * (min(1.,(step+1)/26) if step < 26 else
                   .5*(1+math.cos(math.pi*(step-26)/(512-26))))


def build(root, draws, out, local=False):
    check(root, local)
    lite = set(manifest(root, 'lite', local))
    extra = {k for k in manifest(root, 'full', local) if k[0]=='AVA' and k not in lite}
    cell = 'direct_numeric'
    selected = {}
    observed = {k: {} for k in BOUNDS}
    quotas = Counter()
    used = set()
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    dest = out/'train.jsonl'
    with draws.open(encoding='utf-8-sig', newline='') as f, dest.open('x', encoding='utf-8') as w:
        rows = csv.DictReader(f)
        n = 0
        for n,r in enumerate(rows,1):
            ds = r['dataset']
            path = (draws.parent/r['image_path']).absolute()
            key = (ds,item_key(ds,r.get('original_basename') or path.name))
            if key not in (extra if ds=='AVA' else lite) or not path.is_file():
                raise ValueError('Missing file or incorrect training source')
            y = int(r['fine_label'])
            _,lo,names,_,_ = spec(ds)
            if y not in range(lo,lo+len(names)):
                raise ValueError('Invalid fine label')
            q = soft(ds,r['votes'],r['mos'])
            if ds=='AVA':
                if key in used:
                    raise ValueError('Repeated AVA item')
                used.add(key)
            if ds in BOUNDS:
                observed[ds][key] = float(r['mos'])
            signature = (y,path,r['mos'],r['votes'])
            if selected.setdefault(key,signature) != signature:
                raise ValueError('Inconsistent repeated item')
            quotas['other' if ds in OTHER else ds] += 1
            if n%256 == 0:
                if quotas != Counter(QUOTA):
                    raise ValueError('Incorrect source mix')
                quotas.clear()
            rec = dict(dataset=ds,item_key=key[1],image_path=str(path),target=y,
                       query=protocol(ds,cell)[0],response=response(ds,cell,y),soft=q)
            w.write(json.dumps(rec)+'\n')
    if n != 512*256 or len(used)!=98304 or not OTHER <= {k[0] for k in selected}:
        raise ValueError('Unexpected draw count or coverage')
    for ds,count in [('SPAQ',8900),('ChallengeDB',936),('TAD66K',4096)]:
        values = observed[ds].values()
        if len(values)!=count or (min(values),max(values))!=BOUNDS[ds]:
            raise ValueError('Unexpected coverage or training range')
    meta = dict(cell=cell,training_split='continuation',samples=n,scope='local' if local else 'pinned',
                datasets=sorted({k[0] for k in selected}),mounted_sha256=sha(dest))
    (out/'data_audit.json').write_text(json.dumps(meta,indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','draws','out'):
        ap.add_argument(arg,type=Path)
    ap.add_argument('--local',action='store_true')
    build(**vars(ap.parse_args()))
