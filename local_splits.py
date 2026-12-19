"""Build private keyed manifests from membership supplied by the data holder."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from prepare import META, item_key, sha


def convert(source, root):
    groups = {s: [] for s in ('full', 'lite', 'test')}
    seen = {s: set() for s in groups}
    with source.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ['split', 'dataset', 'original_basename']:
            raise ValueError('Expected split,dataset,original_basename')
        for row in rows:
            s, d, name = (row[k] for k in rows.fieldnames)
            if (None in row or s not in groups or d not in META['counts'] or
                    not name or name != name.strip() or '/' in name or '\\' in name):
                raise ValueError('Invalid membership row')
            key = item_key(d, name)
            if key in seen[s]:
                raise ValueError('Duplicate normalized key within split')
            groups[s].append((d, key))
            seen[s].add(key)
    if not all(seen.values()) or not seen['lite'] <= seen['full'] or seen['full'] & seen['test']:
        raise ValueError('Require nonempty lists, Lite within Full and disjoint test keys')
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = root/'data'
    data.mkdir()
    summary = {'scope': 'local', 'counts': {}, 'sha256': {}}
    for split, records in groups.items():
        dest = data/(split+'.csv')
        with dest.open('x', encoding='utf-8', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['position','dataset','item_key'])
            for pos, (ds, key) in enumerate(records, 1):
                w.writerow([pos, ds, key])
        summary['counts'][split] = dict(Counter(ds for ds, _ in records))
        summary['sha256'][split] = sha(dest)
    (root/'local.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('membership', type=Path)
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    print(json.dumps(convert(args.membership, args.out), indent=2))
