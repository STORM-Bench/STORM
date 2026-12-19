"""Check released split keys or join them to a private local index. Python 3.10+."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from protocol import parse, protocol, response, spec

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / 'splits.json').read_text(encoding='utf-8'))
DOMAINS = {'FAE': ['Adience', 'Morph', 'CACD', 'UTK'],
           'IAA': ['AVA', 'TAD66K', 'Aesthetic'], 'IQA': ['SPAQ', 'ChallengeDB', 'KonIQ'],
           'DR': ['Eyepacs', 'DeepDRiD', 'APTOS']}
CELLS = [f'{s}_{t}' for t in ['numeric', 'text', 'mixed'] for s in ['direct', 'coarse']]
EDGES = json.loads((BASE / 'edges.json').read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def item_key(dataset, basename):
    name = unicodedata.normalize("NFC", basename).casefold()
    return hashlib.sha256(("storm-split-v1\0" + dataset + "\0" + name).encode("utf-8")).hexdigest()


def manifest(root, split, local=False):
    path = root / 'data' / (split + '.csv')
    meta = json.loads((root/'local.json').read_text(encoding='utf-8')) if local else META
    if sha(path) != meta['sha256'][split]:
        raise ValueError(f'{split}: unexpected bytes. Use original CSV files with LF endings.')
    with path.open(encoding='utf-8', newline='') as f:
        rows = csv.reader(f)
        if next(rows) != ['position', 'dataset', 'item_key']:
            raise ValueError('Bad schema')
        for pos, (idx, ds, key) in enumerate(rows, 1):
            if idx != str(pos) or ds not in META['counts'] or not re.fullmatch('[0-9a-f]{64}', key):
                raise ValueError(f'Invalid {split} record at position {pos}')
            yield ds, key


def check(root, local=False):
    seen = {}
    for split in ['full', 'lite', 'test']:
        seen[split] = set()
        counts = Counter()
        for ds, key in manifest(root, split, local):
            counts[ds] += 1
            seen[split].add((ds, key))
        expected = (json.loads((root/'local.json').read_text())['counts'][split] if local
                    else {d:v[split] for d,v in META['counts'].items()})
        if not counts or len(seen[split]) != counts.total() or counts != Counter(expected):
            raise ValueError(f'{split}: duplicates or count mismatch')
        print(split, counts.total(), 'unique keys')
    if not seen['lite'] <= seen['full'] or seen['full'] & seen['test']:
        raise ValueError('Unexpected split overlap')
    print('Local user-defined split' if local else 'Pinned split', 'PASS. Lite within Full. No training/test key overlap.')


def target(record, split):
    ds = record['dataset']
    _, lo, names, _, _ = spec(ds)
    if record.get('fine_label', '').strip():
        y = int(record['fine_label'])
    elif ds in EDGES and record.get('mos', '').strip():
        x = float(record['mos'])
        edges = EDGES[ds]['test' if split == 'test' else 'train']
        if not math.isfinite(x) or not (edges[0] - 1e-8 <= x <= edges[-1] + 1e-8):
            raise ValueError('MOS outside the protocol range')
        y = bisect_left(edges[1:-1], x)
    elif ds == 'Aesthetic' and record.get('votes', '').strip():
        votes = [int(x) for x in record['votes'].split()]
        if min(votes) < 1 or max(votes) > 5:
            raise ValueError('Expected votes in 1..5')
        y = min(votes) - 1
    else:
        raise ValueError(f'Missing local target for {ds}')
    if y not in range(lo, lo + len(names)):
        raise ValueError(f'Out-of-range {ds} target')
    return y


def build(index, out, cell, selected, listings, check_files=True, scope="local"):
    """Only write local files after finding all required keys and targets."""
    if len(set(listings) & {'lite','full'}) > 1:
        raise ValueError('Use separate preparation directories')
    needed = {}
    for split, rows in listings.items():
        for ds, key in rows:
            if ds in selected:
                if key in needed:
                    raise ValueError('Repeated split key')
                needed[key] = (ds, split)
    local = {}
    with index.open(encoding='utf-8-sig', newline='') as f:
        for rec in csv.DictReader(f):
            ds = rec['dataset']
            if ds not in META['counts']:
                raise ValueError(f'Unknown dataset {ds}')
            if ds not in selected:
                continue
            path = Path(rec['image_path']).expanduser()
            name = rec.get('original_basename', '').strip() or path.name
            key = item_key(ds, name)
            if key not in needed:
                continue
            if key in local:
                raise ValueError(f'Duplicate local key for {ds}')
            path = index.parent / path
            if check_files and not path.is_file():
                raise FileNotFoundError(f'Image not found for {ds}')
            local[key] = (str(path.absolute()), target(rec, needed[key][1]))
    missing = Counter(ds for k, (ds, s) in needed.items() if k not in local)
    if missing or not needed:
        raise ValueError(f'Incomplete coverage by dataset: {dict(missing)}')
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    audit = dict(scope=scope, cell=cell, datasets=sorted(selected), files={})
    for split, rows in listings.items():
        dest = out / ('test.jsonl' if split == 'test' else 'train.jsonl')
        n = 0
        with dest.open('x', encoding='utf-8') as f:
            for ds, key in rows:
                if ds not in selected:
                    continue
                path, y = local[key]
                rec = dict(dataset=ds, item_key=key, image_path=path, target=y)
                if split != 'test':
                    rec.update(query=protocol(ds, cell)[0], response=response(ds, cell, y))
                    if parse(ds, cell, rec['response'])[0] != y:
                        raise ValueError('Non-round-tripping label')
                f.write(json.dumps(rec)+'\n')
                n += 1
        audit['files'][dest.name] = {'rows': n, 'sha256': sha(dest)}
        if split != 'test':
            audit.update(samples=n, mounted_sha256=sha(dest), training_split=split)
    (out / 'data_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('release', type=Path, help='Directory containing data/{full,lite,test}.csv')
    ap.add_argument('--index', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--cell', choices=CELLS, default='coarse_mixed')
    ap.add_argument('--domain', choices=list(DOMAINS))
    ap.add_argument('--split', choices=['lite', 'full'], default='lite')
    ap.add_argument('--test-only', action='store_true')
    ap.add_argument('--utk-only', action='store_true')
    ap.add_argument('--local', action='store_true', help='Use user-defined manifests pinned by local.json')
    a = ap.parse_args()
    if a.split == 'full' and (a.cell != 'coarse_mixed' or a.domain or a.utk_only or a.test_only):
        ap.error('Full requires joint coarse_mixed and a training split')
    check(a.release, a.local)
    if a.index is None and a.out is None:
        return
    if a.index is None or a.out is None:
        ap.error('Specify --index and --out together')
    if a.domain and (a.cell != 'coarse_mixed' or a.utk_only):
        ap.error('Use coarse_mixed for a domain comparison. Do not combine domain and UTK filters.')
    selected = {'UTK'} if a.utk_only else set(DOMAINS[a.domain] if a.domain else META['counts'])
    splits = ['test'] if a.test_only or a.utk_only else [a.split, 'test']
    data = {s: list(manifest(a.release, s, a.local)) for s in splits}
    print(json.dumps(build(a.index, a.out, a.cell, selected, data, scope="local" if a.local else "pinned"), indent=2))


if __name__ == '__main__':
    main()
