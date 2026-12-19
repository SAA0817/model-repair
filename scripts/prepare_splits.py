"""Freeze ID- and exact-pixel-disjoint pilot partitions before fitting models."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(records, config, reviewed_pairs=()):
    # Identical decoded pixels are a single experimental unit; union their tags.
    parent = {r['image_id']: r['image_id'] for r in records}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def union(a, b):
        parent[find(a)] = find(b)
    by_pixel = {}
    for r in records:
        if r['pixel_sha256'] in by_pixel:
            union(r['image_id'], by_pixel[r['pixel_sha256']])
        by_pixel[r['pixel_sha256']] = r['image_id']
    for a, b in reviewed_pairs:
        if a not in parent or b not in parent:
            raise ValueError('Reviewed duplicate ID absent from data')
        union(a, b)
    grouped = defaultdict(list)
    for record in records:
        grouped[find(record['image_id'])].append(record)
    clean, conflicts = [], []
    for pixel_hash, group in sorted(grouped.items()):
        if len({r['label'] for r in group}) != 1:
            conflicts.extend(r['image_id'] for r in group)
            continue
        record = min(group, key=lambda r: r['image_id']).copy()
        record['contexts'] = sorted(set().union(*(set(r['contexts']) for r in group)))
        record['duplicate_ids'] = sorted(r['image_id'] for r in group)
        clean.append(record)
    held = config['held_out_environments']
    observed = config['observed_environments']
    counts = Counter(e for r in clean for e in r['contexts'])
    # Priority to rarer contexts prevents broad tags from consuming every image.
    priority = sorted(held, key=lambda e: (counts[e], e))+sorted(observed, key=lambda e: (counts[e], e))
    for r in clean:
        r['environment'] = next((e for e in priority if e in r['contexts']), 'other')
        r['environment_role'] = ('held_out' if r['environment'] in held else
                                 'observed' if r['environment'] in observed else 'non_target')
        r['y'] = config['classes'].index(r['label'])
    rng = np.random.default_rng(config['seed'])
    cells = defaultdict(list)
    for r in clean:
        cells[(r['environment'], r['label'])].append(r)
    for _, rows in sorted(cells.items()):
        rows.sort(key=lambda r: r['image_id'])
        rows = [rows[i] for i in rng.permutation(len(rows))]
        fractions = config['fractions_'+rows[0]['environment_role']]
        if not np.isclose(sum(fractions.values()), 1):
            raise ValueError('Fractions must sum to one')
        start = 0
        items = list(fractions.items())
        for i, (split, fraction) in enumerate(items):
            end = len(rows) if i == len(items)-1 else start+int(len(rows)*fraction)
            for r in rows[start:end]:
                r['split'] = split
            start = end
    validate(clean, held)
    return clean, {'raw_images': len(records), 'unique_pixel_groups': len(by_pixel),
                   'deduplicated_groups': len(grouped),
                   'retained_images': len(clean), 'conflicting_label_ids': conflicts,
                   'duplicate_images_removed': len(records)-len(grouped),
                   'near_duplicate_audit': f'{len(reviewed_pairs)} visually verified pairs grouped; pHash threshold 4 screening is not exhaustive'}


def validate(records, held):
    if len({r['image_id'] for r in records}) != len(records):
        raise ValueError('Repeated image ID')
    if len({r['pixel_sha256'] for r in records}) != len(records):
        raise ValueError('Repeated image content')
    for r in records:
        if r['split'] in ['feedback_pool', 'reference', 'dev', 'test_seen'] and set(r['contexts']) & set(held):
            raise ValueError('Held-out context contamination')
    if not any(r['split'] == 'train' for r in records):
        raise ValueError('Empty training set')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/pilot.json')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    source = Path('data/raw/metashift/images_manifest.json')
    report = json.loads(source.with_name('download_report.json').read_text())
    if report['errors'] or report['verified'] != report['wanted']:
        raise ValueError('Complete image download before freezing partitions')
    reviewed_path = Path('configs/verified_duplicates.json')
    reviewed = json.loads(reviewed_path.read_text())['pairs'] if reviewed_path.exists() else []
    records, audit = prepare(json.loads(source.read_text()), config, reviewed)
    out = Path('data/processed/metashift')
    out.mkdir(parents=True, exist_ok=True)
    (out/'manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    audit['config'] = config
    audit['input_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    audit['manifest_sha256'] = hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest()
    (out/'split_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    frame = pd.DataFrame(records)
    counts = frame.groupby(['environment', 'label', 'split']).size().unstack(fill_value=0)
    counts.to_csv(out/'split_counts.csv')
    print(counts.to_string())
    print(json.dumps({k:v for k,v in audit.items() if k != 'config'}, indent=2))


if __name__ == '__main__':
    main()
