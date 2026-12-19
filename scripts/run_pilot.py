"""Development-only pilot. Final test metrics are intentionally inaccessible here."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from repairlab.core import Head, metrics, repair, sample_feedback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget', type=int, default=32)
    parser.add_argument('--draws', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = json.loads(Path('configs/pilot.json').read_text())
    frame = pd.DataFrame(json.loads(Path('data/processed/metashift/manifest.json').read_text()))
    features = np.load('artifacts/features/metashift_clip.npz')
    provenance = json.loads(Path('artifacts/features/provenance.json').read_text())
    if provenance['manifest_sha256'] != hashlib.sha256(Path('data/processed/metashift/manifest.json').read_bytes()).hexdigest():
        raise ValueError('Stale feature cache')
    if features['image_ids'].tolist() != frame.image_id.tolist():
        raise ValueError('Manifest row mismatch')
    allowed = frame.split.isin(['feedback_pool', 'reference', 'dev']).to_numpy()
    # Strip all training and final-test rows before optimization or evaluation.
    frame = frame.loc[allowed].reset_index(drop=True)
    y = torch.tensor(frame.y.to_numpy(), dtype=torch.long)
    env_values = frame.environment.to_numpy()
    env_map = {e:i for i,e in enumerate(sorted(set(env_values)))}
    env = torch.tensor([env_map[e] for e in env_values])
    pool, ref, dev = [frame.split.to_numpy() == s for s in ['feedback_pool','reference','dev']]
    groups = env*2+y
    output = Path('artifacts/pilot')
    output.mkdir(parents=True, exist_ok=True)
    rows, skipped, edits = [], [], []
    methods = [('M2_concept_dense_pooled','concepts','pooled',None),
               ('M3_concept_sparse_pooled','concepts','pooled',config['k']),
               ('M4_concept_sparse_consistent','concepts','consistent',config['k']),
               ('M5_concept_dense_consistent','concepts','consistent',None),
               ('M1_visual_dense_pooled','visual','pooled',None),
               ('M6_visual_dense_consistent','visual','consistent',None)]
    for model_seed in config['model_seeds']:
        heads, xs = {}, {}
        for representation in ['concepts','visual']:
            saved = np.load(f'artifacts/initial/{representation}_seed{model_seed}.npz')
            if str(saved['manifest_sha256']) != provenance['manifest_sha256'] or str(saved['concepts_sha256']) != provenance['concepts_sha256']:
                raise ValueError('Initial classifier belongs to a different feature/split version')
            heads[representation] = Head(torch.tensor(saved['weight']), torch.tensor(saved['bias']))
            xs[representation] = torch.tensor((features[representation][allowed]-saved['mean'])/saved['scale'])
        with torch.no_grad():
            pred = heads['concepts'].logits(xs['concepts']).argmax(1).numpy()
        for coverage in config['coverage']:
            for observed in itertools.combinations(config['observed_environments'], coverage):
                for draw in range(args.draws):
                    block = {'model_seed': model_seed, 'budget': args.budget, 'coverage': coverage,
                             'environments': list(observed), 'draw': draw}
                    try:
                        idx = sample_feedback(pred, y.numpy(), env_values, pool, observed,
                                              args.budget, config['seed']+draw)
                    except ValueError as error:
                        skipped.append({**block, 'reason': str(error)})
                        break
                    for name, representation, mode, k in methods:
                        base, x = heads[representation], xs[representation]
                        candidates = []
                        for preservation in [0.1, 1., 10.]:
                            edited, details = repair(base, x[idx], y[idx], env[idx], x[ref], mode=mode, k=k,
                                                     preservation=preservation, steps=160)
                            score = metrics(base, edited, x[dev], y[dev], groups[dev])
                            feedback = metrics(base, edited, x[idx], y[idx], groups[idx])
                            record = {**block, 'method': name, 'preservation': preservation,
                                      'development': score, 'feedback': feedback,
                                      'feedback_ids': frame.iloc[idx].image_id.tolist(), 'edit': details,
                                      'evaluation_scope': 'development_only_not_transfer_evidence'}
                            rows.append(record)
                            if score['break_rate'] is not None and score['break_rate'] <= config['damage_budget']:
                                candidates.append((score['macro_gain_pp'], -details['delta_norm'], record))
                        positive = [c for c in candidates if c[0] > 0]
                        selected = max(positive, key=lambda c: (c[0], c[1]))[2] if positive else None
                        edits.append({**block, 'method': name, 'selected_preservation':
                                      selected['preservation'] if selected else None,
                                      'selection': 'repair' if selected else 'no_repair'})
                    print(f'Completed seed={model_seed}, environments={observed}, draw={draw}', flush=True)
    (output/'development_results.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    (output/'selected_configs.json').write_text(json.dumps(edits, indent=2), encoding='utf-8')
    (output/'skipped_conditions.json').write_text(json.dumps(skipped, indent=2), encoding='utf-8')
    print(f'{len(rows)} development evaluations; {len(skipped)} skipped conditions; no final test access')


if __name__ == '__main__':
    main()
