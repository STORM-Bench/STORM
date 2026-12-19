"""Local equality audit. Keep content digests and excluded keys in process."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from prepare import sha


def open_rgb(path, fallbacks=None):
    from PIL import Image, ImageFile
    try:
        with Image.open(path) as image:
            return image.convert('RGB')
    except OSError as exc:
        if 'truncated' not in str(exc).lower():
            raise
        old = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            with Image.open(path) as image:
                result = image.convert('RGB')
            if fallbacks is not None:
                fallbacks['truncated'] += 1
            return result
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = old


def fingerprints(path, counts):
    with open_rgb(path, counts) as image:
        digest = hashlib.sha256(struct.pack('>II', *image.size))
        digest.update(image.tobytes())
    return sha(Path(path)), digest.digest()


def matches(truth, folders):
    """Test lookup across collections. Stream training images once per supplied list."""
    index = [{}, {}]
    counts = Counter()
    for key, row in truth.items():
        for table, h in zip(index, fingerprints(row['image_path'], counts)):
            table.setdefault(h, []).append(key)
    hits = [set(), set()]
    train_counts = []
    for folder in folders:
        path = folder/'train.jsonl'
        meta = json.loads((folder/'data_audit.json').read_text())
        if sha(path) != meta['mounted_sha256']:
            raise ValueError('Training records changed')
        stats = Counter()
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                stats['n'] += 1
                for i, h in enumerate(fingerprints(row['image_path'], stats)):
                    if h in index[i]:
                        stats[('bytes','rgb')[i]] += 1
                        hits[i].update(index[i][h])
        if stats['n'] != meta['samples']:
            raise ValueError('Training size mismatch')
        train_counts.append(dict(stats))
    union = hits[0] | hits[1]
    return union, dict(train=train_counts, test_truncated=counts['truncated'],
                       byte_matches=len(hits[0]), rgb_matches=len(hits[1]),
                       excluded=len(union), by_dataset=dict(Counter(k[0] for k in union)))
