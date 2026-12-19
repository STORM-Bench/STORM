"""Reparse predictions by key. The denominator for accuracy includes invalid outputs."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
from statistics import mean

from prepare import CELLS, DOMAINS, sha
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
    classification = [s['acc'] for ds,s in stats.items() if ds not in ('CACD','Morph','UTK')]
    return dict(cell=cell, n=n, classification_macro_acc=mean(classification) if classification else None, micro_acc=sum(s['correct'] for s in stats.values())/n,
                macro_acc=mean(s['acc'] for s in stats.values()), datasets=dict(stats))


def pair(truth, a, b):
    results = {}
    for key, row in truth.items():
        ds = key[0]
        y = row['target']
        x, z = [parse(ds, p[key]['cell'], p[key]['raw'])[0] for p in [a, b]]
        s = results.setdefault(ds, dict(n=0, net=0, a_only_correct=0, b_only_correct=0,
                                        common=0, a_abs=0, b_abs=0, delta_error=0))
        s['n'] += 1
        s['a_only_correct'] += int(x == y and z != y)
        s['b_only_correct'] += int(x != y and z == y)
        s['net'] += int(z == y) - int(x == y)
        if x is not None and z is not None:
            s['common'] += 1
            s['a_abs'] += abs(x-y)
            s['b_abs'] += abs(z-y)
            s['delta_error'] += abs(z-y) - abs(x-y)
    for s in results.values():
        s.update(a_mae_common=s['a_abs']/s['common'] if s['common'] else None,
                 b_mae_common=s['b_abs']/s['common'] if s['common'] else None,
                 delta_acc_pp=100*s['net']/s['n'],
                 delta_mae_common=s['delta_error']/s['common'] if s['common'] else None)
    return dict(by_dataset=results, macro_pp=mean(s['delta_acc_pp'] for s in results.values()),
                micro_pp=100*sum(s['net'] for s in results.values())/len(truth))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('predictions', type=Path, help='First JSONL. Other files may be pooled over disjoint domains.')
    p.add_argument('--against', nargs='+', type=Path, help='Report these predictions minus the first')
    p.add_argument('--domain-comparison', action='store_true', help='Exclude HCI from the first (joint) file')
    p.add_argument('--exclude-training', type=Path, nargs='+', help='Prepared directories for a separate common exclusion analysis')
    p.add_argument('--intervals', action='store_true')
    args = p.parse_args()
    if args.intervals and not args.against:
        p.error('--intervals requires --against')
    test = args.data / 'test.jsonl'
    if sha(test) != json.loads((args.data/'data_audit.json').read_text())['files']['test.jsonl']['sha256']:
        raise ValueError('Changed test manifest')
    scope = json.loads((args.data/'data_audit.json').read_text()).get('scope','unknown')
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
    report = dict(scope=scope,first=checked(a))
    if args.against:
        if args.domain_comparison:
            if len(args.against)!=4 or report['first']['cell']!='coarse_mixed':
                raise ValueError('Expected Joint coarse_mixed and four experts')
        b = {}
        for file in args.against:
            part = read(file)
            if args.domain_comparison:
                if {k[0] for k in part} not in [set(domain) for domain in DOMAINS.values()]:
                    raise ValueError('An expert must cover its whole domain')
                if any(t['cell']!='coarse_mixed' for t in part.values()):
                    raise ValueError('Use coarse_mixed for all domain models')
            if b.keys() & part.keys():
                raise ValueError('Overlapping predictions')
            b.update(part)
        report.update(second=checked(b), second_minus_first=pair(truth, a, b))
    if args.intervals:
        from paired import intervals
        report['paired_95'] = intervals(truth, a, b)
    if args.exclude_training:
        from content import matches
        excluded, report['content_audit'] = matches(truth, args.exclude_training)
        truth = {k:v for k,v in truth.items() if k not in excluded}
        a = {k:a[k] for k in truth}
        sub = report['sensitivity'] = dict(first=checked(a))
        if args.against:
            b = {k:b[k] for k in truth}
            sub.update(second=checked(b), second_minus_first=pair(truth, a, b))
            if args.intervals:
                sub['paired_95'] = intervals(truth, a, b)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
