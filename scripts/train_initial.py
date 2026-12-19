"""Fit initial heads; report repair feasibility without looking at final test scores."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from repairlab.core import fit_head, sample_feedback


def main():
    torch.set_num_threads(4)
    manifest_path = Path('data/processed/metashift/manifest.json')
    records = json.loads(manifest_path.read_text())
    frame = pd.DataFrame(records)
    config = json.loads(Path('configs/pilot.json').read_text())
    cache = np.load('artifacts/features/metashift_clip.npz')
    provenance = json.loads(Path('artifacts/features/provenance.json').read_text())
    if provenance['manifest_sha256'] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError('Stale feature cache')
    if cache['image_ids'].tolist() != frame.image_id.tolist():
        raise ValueError('Feature/manifest row mismatch')
    out = Path('artifacts/initial')
    out.mkdir(parents=True, exist_ok=True)
    train = frame.split.to_numpy() == 'train'
    y = torch.tensor(frame.y.to_numpy(), dtype=torch.long)
    audit_rows, feasibility = [], []
    for representation in ['concepts', 'visual']:
        raw = cache[representation]
        mean, scale = raw[train].mean(0), raw[train].std(0).clip(1e-6)
        x = torch.tensor((raw-mean)/scale, dtype=torch.float32)
        for seed in config['model_seeds']:
            head = fit_head(x[train], y[train], seed=seed)
            np.savez(out/f'{representation}_seed{seed}.npz', weight=head.weight.numpy(), bias=head.bias.numpy(),
                     mean=mean, scale=scale, manifest_sha256=provenance['manifest_sha256'],
                     concepts_sha256=provenance['concepts_sha256'])
            # Deliberately score only train/feedback/reference/dev; final tests remain unopened.
            allowed = frame.split.isin(['train', 'feedback_pool', 'reference', 'dev']).to_numpy()
            pred = np.full(len(frame), -1, dtype=int)
            confidence = np.full(len(frame), np.nan)
            with torch.no_grad():
                probabilities = head.logits(x[allowed]).softmax(1)
                pred[allowed] = probabilities.argmax(1).numpy()
                confidence[allowed] = probabilities.max(1).values.numpy()
            diagnostics = frame.loc[allowed, ['image_id', 'split', 'environment', 'label', 'y']].copy()
            diagnostics['prediction'] = pred[allowed]
            diagnostics['confidence'] = confidence[allowed]
            diagnostics.to_csv(out/f'{representation}_seed{seed}_development_predictions.csv', index=False)
            for (split, env, label), indices in frame[allowed].groupby(['split', 'environment', 'label']).groups.items():
                idx = np.array(list(indices))
                errors = int((pred[idx] != frame.y.to_numpy()[idx]).sum())
                audit_rows.append({'representation': representation, 'seed': seed, 'split': split,
                                   'environment': env, 'label': label, 'n': len(idx), 'errors': errors,
                                   'accuracy': 1-errors/len(idx)})
            if representation == 'concepts':
                for budget, q in itertools.product(config['feedback_budgets'], config['coverage']):
                    for environments in itertools.combinations(config['observed_environments'], q):
                        try:
                            sample_feedback(pred, frame.y.to_numpy(), frame.environment.to_numpy(),
                                            frame.split.to_numpy() == 'feedback_pool', environments, budget, 0)
                            reason = None
                        except ValueError as error:
                            reason = str(error)
                        feasibility.append({'seed': seed, 'budget': budget, 'coverage': q,
                                            'environments': list(environments), 'feasible': reason is None,
                                            'reason': reason})
    pd.DataFrame(audit_rows).to_csv(out/'development_audit.csv', index=False)
    (out/'feedback_feasibility.json').write_text(json.dumps(feasibility, indent=2), encoding='utf-8')
    print(pd.DataFrame(audit_rows).query("split == 'feedback_pool'").to_string(index=False))
    print('Feasible feedback configurations:', sum(r['feasible'] for r in feasibility), '/', len(feasibility))
    print('Final test scores have NOT been computed.')


if __name__ == '__main__':
    main()
