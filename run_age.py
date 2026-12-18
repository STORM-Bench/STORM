"""Run one private UTK shard with the frozen 3B model."""
from collections import defaultdict
import argparse
import itertools
import json
from pathlib import Path
import random
import time
from statistics import mean

import age
from prepare import sha


def plan(rows, matched, shards):
    indexed = list(enumerate(rows))
    rng = random.Random(42)
    if matched:
        rng.shuffle(indexed)
    blocks = [[] for _ in range(shards)]
    for i, (index, row) in enumerate(indexed):
        rank = i % shards
        if matched:
            if not blocks[rank]:
                blocks[rank] = list(itertools.permutations(age.keys))
                rng.shuffle(blocks[rank])
            order = blocks[rank].pop()
        else:
            order = list(itertools.product(age.SCALES, ('text', 'numeric'), age.MODES))
            random.Random(age.SEED + index).shuffle(order)
        yield rank, row, order


def predict(en, row, order, matched):
    actual = row['target']
    out = []
    lengths = {}
    for cond in order:
        if matched:
            k, method = age.keys[cond]
            style = 'numeric'
        else:
            k, style, method = cond
        bins = age.fine_bins(k)
        calls = []
        en.sync()
        start = time.perf_counter_ns()
        with en.image.open(row['image_path']) as im:
            image = im.convert('RGB')
            if matched:
                calls.append(en.ask(image, age.prompts[cond]))
        if not matched:
            fine, group, status, path = age.decide(en, image, method, bins, style, 5, calls)
        en.sync()
        elapsed = time.perf_counter_ns() - start
        if matched:
            scoring = age.score(cond, calls[0], actual)
            fine = scoring['pred']
            consistent = scoring['coarse_consistent']
            lengths_now = tuple(calls[0][x] for x in ['input_tokens', 'image_tokens'])
            if lengths.setdefault(k, lengths_now) != lengths_now:
                raise ValueError('Unmatched input lengths')
        else:
            consistent = age.group_of(bins[fine]) == group if group is not None and status == 'ok' else None
        gold = age.age_id(actual, bins)
        out.append(dict(item_key=row['item_key'], matched=matched, k=k, method=method, style=style,
                        pred=fine, valid=fine is not None, correct=fine == gold, consistent=consistent,
                        abs_error_years=abs(mean(bins[fine])-actual) if fine is not None else None,
                        calls=len(calls), elapsed_ns=elapsed,
                        **{name: sum(c[name] for c in calls)
                           for name in ('image_tokens','input_tokens','generated_tokens')}))
    return out


def report(paths):
    cells = defaultdict(list)
    for file in paths:
        with file.open(encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                cells[(r['matched'], r['k'], r['style'], r['method'])].append(r)
    if not cells:
        raise ValueError('Empty results')
    keys = None
    for group, rows in sorted(cells.items()):
        these = {r['item_key'] for r in rows}
        if len(rows) != len(these) or (keys is not None and keys != these):
            raise ValueError('Duplicate or inconsistent coverage')
        keys = these
        valid = [r for r in rows if r['valid']]
        print(json.dumps(dict(condition=group, n=len(rows), valid=len(valid),
              accuracy=mean(int(r['correct']) for r in rows),
              mae_years=mean(r['abs_error_years'] for r in valid) if valid else None,
              latency_ms=mean(r['elapsed_ns'] for r in rows)/1e6,
              **{name:mean(r[name] for r in rows) for name in ('input_tokens','generated_tokens','calls')})))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summarize', type=Path, nargs='+')
    p.add_argument('--data', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--matched', action='store_true')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    a = p.parse_args()
    if a.summarize:
        return report(a.summarize)
    if not (a.data and a.out and a.weights and 0 <= a.rank < a.shards <= 2410):
        p.error('Supply --data --weights --out and a valid shard index')
    a.weights = a.weights.resolve(strict=True)
    a.threads, a.max_pixels, a.max_new_tokens = 4, 12544, 12
    file = a.data/'test.jsonl'
    if sha(file) != json.loads((a.data/'data_audit.json').read_text())['files']['test.jsonl']['sha256']:
        raise ValueError('Changed manifest')
    with file.open() as f:
        rows = [r for r in map(json.loads,f) if r['dataset']=='UTK']
    if len(rows) != 2410:
        raise ValueError('Expected the full fixed UTK test split')
    en = age.Engine(a)
    if a.matched:
        for c in list(age.keys)*2:
            en.ask(en.image.new('RGB',(112,112)), age.prompts[c])
    else:
        en.ask(en.image.new('RGB',(112,112),(128,128,128)), 'Reply with the integer 1.')
    with a.out.open('x',encoding='utf-8') as f:
        for rank, row, order in plan(rows, a.matched, a.shards):
            if rank == a.rank:
                for output in predict(en, row, order, a.matched):
                    print(json.dumps(output), file=f)
                f.flush()
    report([a.out])


if __name__=='__main__':
    main()
