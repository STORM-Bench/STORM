"""Reparse predictions by key. The denominator for accuracy includes invalid outputs."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
from statistics import mean

from prepare import CELLS, sha
from protocol import parse, spec
from audit.scoring_rules.scoring import score as audit_score


def read(path):
    result = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            key = row['dataset'], row['item_key']
            if key in result:
                raise ValueError('Duplicate record')
            result[key] = row
    if not result:
        raise ValueError('No records')
    return result


def summarize(truth, raw, cell):
    if truth.keys() != raw.keys():
        raise ValueError('Unexpected, missing or mismatched keys')
    stats = defaultdict(lambda: dict(n=0, valid=0, correct=0, explicit_out_of_range=0, other_invalid=0, abs_error=0, both_valid=0, conflicts=0))
    for (ds, key), row in truth.items():
        prediction = raw[ds, key]
        if prediction['cell'] != cell:
            raise ValueError('Wrong answer protocol')
        y = row['target']
        value, group = parse(ds, cell, prediction['raw'])
        s = stats[ds]
        s['n'] += 1
        check = audit_score(ds, cell, prediction['raw'], y)
        if (check['fine'], check['coarse']) != (value, group):
            raise ValueError("Parser disagreement")
        if not check['fine_valid']:
            s[check['status']] += 1
        if value is not None:
            s['valid'] += 1
            s['correct'] += int(value == y)
            s['abs_error'] += abs(value-y)
            if group is not None:
                expected = next(i for i, hi in enumerate(spec(ds)[3]) if value <= hi)
                s['both_valid'] += 1
                s['conflicts'] += int(expected != group)
    for s in stats.values():
        s['acc'] = s['correct']/s['n']
        s['mae_valid'] = s['abs_error']/s['valid'] if s['valid'] else None
    n = sum(s['n'] for s in stats.values())
    return dict(cell=cell, n=n, micro_acc=sum(s['correct'] for s in stats.values())/n,
                macro_acc=mean(s['acc'] for s in stats.values()), datasets=dict(stats))


def pair(truth, a, b):
    results = {}
    for key, row in truth.items():
        ds = key[0]
        y = row['target']
        x, z = [parse(ds, p[key]['cell'], p[key]['raw'])[0] for p in [a, b]]
        s = results.setdefault(ds, dict(n=0, net=0, a_only_correct=0, b_only_correct=0,
                                        common=0, delta_error=0))
        s['n'] += 1
        s['a_only_correct'] += int(x == y and z != y)
        s['b_only_correct'] += int(x != y and z == y)
        s['net'] += int(z == y) - int(x == y)
        if x is not None and z is not None:
            s['common'] += 1
            s['delta_error'] += abs(z-y) - abs(x-y)
    for s in results.values():
        s.update(delta_acc_pp=100*s['net']/s['n'],
                 delta_mae_common=s['delta_error']/s['common'] if s['common'] else None)
    return dict(by_dataset=results, macro_pp=mean(s['delta_acc_pp'] for s in results.values()),
                micro_pp=100*sum(s['net'] for s in results.values())/len(truth))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('predictions', type=Path, help='First JSONL. Other files may be pooled over disjoint domains.')
    p.add_argument('--against', nargs='+', type=Path, help='Report these predictions minus the first')
    p.add_argument('--domain-comparison', action='store_true', help='Exclude HCI from the first (joint) file')
    args = p.parse_args()
    test = args.data / 'test.jsonl'
    if sha(test) != json.loads((args.data/'data_audit.json').read_text())['files']['test.jsonl']['sha256']:
        raise ValueError('Changed test manifest')
    truth = read(test)
    a = read(args.predictions)
    if truth.keys() != a.keys():
        raise ValueError('First run must cover the supplied test manifest')
    if args.domain_comparison:
        if not args.against:
            p.error('--domain-comparison requires --against')
        truth = {k:v for k,v in truth.items() if k[0] != 'HistoricalColor'}
        a = {k:a[k] for k in truth}
    def checked(rows):
        cell = next(iter(rows.values()))['cell']
        if cell not in CELLS:
            raise ValueError('Unknown protocol')
        return summarize(truth, rows, cell)
    report = dict(first=checked(a))
    if args.against:
        b = {}
        for file in args.against:
            part = read(file)
            if b.keys() & part.keys():
                raise ValueError('Overlapping predictions')
            b.update(part)
        report.update(second=checked(b), second_minus_first=pair(truth, a, b))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
