"""Isolated, auditable small-development runner; intentionally no test scoring API."""
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from .core import Head, repair, sample_feedback

ALLOWED = ('train', 'feedback_pool', 'reference', 'dev')
TEST_SPLITS = ('test_seen', 'test_unseen', 'test_non_target')
# name, representation, objective, sparsity, update bias
METHODS = (
    ('concept_dense_bias_pooled', 'concepts', 'pooled', None, True),
    ('concept_dense_fixed_bias_pooled', 'concepts', 'pooled', None, False),
    ('concept_sparse_pooled', 'concepts', 'pooled', 4, False),
    ('concept_sparse_consistent', 'concepts', 'consistent', 4, False),
    ('visual_dense_bias_pooled', 'visual', 'pooled', None, True),
)
CODE = ('scripts/run_development_v2.py', 'repairlab/development_v2.py',
        'repairlab/core.py', 'configs/development_v2.json',
        'scripts/train_initial.py', 'scripts/run_pilot.py', 'configs/pilot.json')
INPUTS = ('data/processed/metashift/manifest.json', 'artifacts/features/metashift_clip.npz',
          'artifacts/features/provenance.json', 'configs/concepts.json',
          'artifacts/initial/concepts_seed0.npz', 'artifacts/initial/visual_seed0.npz')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


SMOKE_STATUS = 'engineering_smoke_not_research_evidence'


def all_conditions(config):
    return [tuple(c) for q in config['coverage']
            for c in itertools.combinations(config['observed_environments'], q)]


def conditions(config):
    if config.get('mode', 'development') == 'engineering_smoke':
        return [tuple(c) for c in config['execution_conditions']]
    return all_conditions(config)


def validate_invocation(config, engineering_smoke=False):
    """Independent CLI/run opt-in: a config alone cannot enable smoke."""
    smoke = config.get('mode', 'development') == 'engineering_smoke'
    if smoke != engineering_smoke:
        raise ValueError('Smoke mode requires both smoke config and --engineering-smoke; modes cannot mix')
    estimate(config)


def estimate(config, n=0):
    mode = config.get('mode', 'development')
    if mode not in ('development', 'engineering_smoke'):
        raise ValueError('Unknown execution mode')
    smoke = mode == 'engineering_smoke'
    if config['model_seeds'] != [0] or config['budget'] != 4:
        raise ValueError('Small development requires existing seed0 and B=4')
    if config['coverage'] != [1, 2] or len(set(config['observed_environments'])) != 4:
        raise ValueError('Need all four singleton and six pair conditions')
    if set(config['observed_environments']) != {'wall', 'window', 'ground', 'table'}:
        raise ValueError('Unexpected feedback environments')
    if smoke:
        selected = config.get('execution_conditions')
        legal = {frozenset(c) for c in all_conditions(config)}
        if (config.get('status') != SMOKE_STATUS or not isinstance(selected, list)
                or len(selected) != 2 or any(not isinstance(c, list) for c in selected)):
            raise ValueError('Smoke requires explicit status and one q1/one q2 condition')
        if (sorted(map(len, selected)) != [1, 2] or
                any(any(not isinstance(e, str) for e in c) or len(c) != len(set(c))
                    or frozenset(c) not in legal for c in selected)
                or len({frozenset(c) for c in selected}) != len(selected)):
            raise ValueError('Illegal or duplicate smoke conditions')
        if (len(config['draw_seeds']) != 1 or len(config['preservation']) != 1
                or config['alpha'] != [0., 0.5, 1.] or config['steps'] != 160):
            raise ValueError('Smoke requires one draw/lambda, alpha=[0,0.5,1], full 160 steps')
        if (not 1 <= config.get('max_fits', 0) <= 20
                or not 1 <= config['max_candidates'] <= 80):
            raise ValueError('Smoke hard limits: max_fits<=20, max_candidates<=80')
    elif ('execution_conditions' in config or config.get('status') == SMOKE_STATUS):
        raise ValueError('Smoke fields/status forbidden in normal development')
    elif len(set(config['draw_seeds'])) < 5 or len(config['draw_seeds']) != len(set(config['draw_seeds'])):
        raise ValueError('Need at least five unique fixed draw seeds')
    if config['k'] != 4 or not config['steps'] >= 4:
        raise ValueError('Development sparsity requires k=4 and steps>=4')
    if (not config['preservation'] or any(v < 0 for v in config['preservation'])
            or not config['alpha'] or 0 not in config['alpha']
            or any(not 0 <= a <= 1 for a in config['alpha'])
            or config['lr'] <= 0 or config['magnitude'] < 0
            or config['damage_budget'] != 0.01):
        raise ValueError('Invalid development search parameters')
    blocks = len(conditions(config)) * len(config['draw_seeds'])
    singleton_blocks = sum(len(c) == 1 for c in conditions(config))*len(config['draw_seeds'])
    # Two representation-specific M0s; every method has exactly the same grid.
    candidates = blocks * (2 + len(METHODS)*len(config['preservation'])*len(config['alpha']))
    fits = (blocks*len(METHODS)-singleton_blocks)*len(config['preservation'])
    result = {'blocks': blocks, 'candidate_scores': candidates, 'fits': fits,
              'optimizer_steps': fits*config['steps'],
              'extra_column_gradient_passes': (2*blocks-singleton_blocks)*
                  len(config['preservation'])*config['k'],
              'prediction_rows_upper_bound': candidates*n + 2*n,
              'budget_scope': 'B=4 repair feedback only; screening/reference/dev labels not included'}
    if config['max_candidates'] < candidates:
        raise ValueError(f'Candidate budget exceeded: need {candidates}, cap {config["max_candidates"]}')
    if smoke and fits > config['max_fits']:
        raise ValueError('Smoke fit budget exceeded')
    return result


def isolate(records, arrays):
    """Filter before normalization, predictions, audit or candidate construction."""
    unknown = sorted({r['split'] for r in records} - set(ALLOWED) - set(TEST_SPLITS))
    if unknown:
        raise ValueError(f'Unknown split labels: {unknown}')
    mask = np.array([r['split'] in ALLOWED for r in records])
    if len({str(r['image_id']) for r in records}) != len(records):
        raise ValueError('Duplicate image IDs')
    safe = [r for r, keep in zip(records, mask) if keep]
    xs = {name: np.asarray(values[mask], dtype=np.float32) for name, values in arrays.items()}
    if any(not np.isfinite(x).all() for x in xs.values()):
        raise ValueError('Nonfinite non-test features')
    return safe, xs, {'allowed_splits': list(ALLOWED), 'excluded_rows': int((~mask).sum()),
                     'retained_rows': int(mask.sum()), 'test_predictions': 0,
                     'policy': 'test features may be cached; never normalized or passed to Head.logits'}


def predict(head, x):
    with torch.no_grad():
        result = head.logits(x).numpy()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite logits; stopping before candidate scoring')
    return result


def preflight(root, config):
    estimate(config)
    torch.set_num_threads(config['threads'])
    records = json.loads((root / INPUTS[0]).read_text(encoding='utf-8'))
    provenance = json.loads((root / INPUTS[2]).read_text(encoding='utf-8'))
    if sha256(root / INPUTS[0]) != provenance['manifest_sha256']:
        raise ValueError('Stale manifest cache')
    if sha256(root / 'configs/concepts.json') != provenance['concepts_sha256']:
        raise ValueError('Stale vocabulary')
    with np.load(root / INPUTS[1]) as cache:
        if cache['image_ids'].tolist() != [r['image_id'] for r in records]:
            raise ValueError('Feature/manifest row mismatch')
        safe, arrays, isolation = isolate(records, {r: cache[r] for r in ('concepts', 'visual')})
    heads, xs, initial = {}, {}, {}
    for rep in ('concepts', 'visual'):
        with np.load(root / f'artifacts/initial/{rep}_seed0.npz') as saved:
            for key in ('manifest_sha256', 'concepts_sha256'):
                if str(saved[key]) != provenance[key]:
                    raise ValueError('Stale initial head')
            heads[rep] = Head(torch.tensor(saved['weight']), torch.tensor(saved['bias']))
            xs[rep] = torch.tensor((arrays[rep]-saved['mean'])/saved['scale'])
        if not torch.isfinite(xs[rep]).all():
            raise ValueError('Invalid standardized features')
        initial[rep] = predict(heads[rep], xs[rep])
    data = {'records': safe, 'xs': xs, 'heads': heads, 'initial': initial}
    y = np.array([r['y'] for r in safe])
    env = np.array([r['environment'] for r in safe])
    split = np.array([r['split'] for r in safe])
    if not set(y).issubset({0, 1}) or any(not (split == s).any() for s in ALLOWED):
        raise ValueError('Missing required split or unexpected class')
    if any(r['environment'] not in config['observed_environments'] or
           set(r.get('contexts', [])) & {'bed', 'car'}
           for r in safe if r['split'] in ('feedback_pool', 'reference', 'dev')):
        raise ValueError('Repair-time held-out context leakage')
    for s in ('reference', 'dev'):
        if any(not ((split == s) & (env == e) & (y == c)).any()
               for e in config['observed_environments'] for c in (0, 1)):
            raise ValueError(f'Missing environment/class cell in {s}')
    pred = initial['concepts'].argmax(1)
    pool = split == 'feedback_pool'
    cells = [{'environment': e, 'class': c,
              'pool_n': int((pool & (env == e) & (y == c)).sum()),
              'errors': int((pool & (env == e) & (y == c) & (pred != y)).sum())}
             for e in config['observed_environments'] for c in (0, 1)]
    feasibility = []
    for observed in all_conditions(config):
        reasons = [f'{e}/class{c}: need {4//(2*len(observed))}, have {cell["errors"]}'
                   for e in observed for c in (0, 1) for cell in cells
                   if cell['environment'] == e and cell['class'] == c
                   and cell['errors'] < 4//(2*len(observed))]
        feasibility.append({'environments': list(observed), 'feasible': not reasons, 'reasons': reasons})
    data.update(y=y, env=env, split=split)
    audit = {'status': config['status'], 'model_seed': 0, 'isolation': isolation,
             'execution_conditions': [list(c) for c in conditions(config)],
             'screening_pool_n': int(pool.sum()), 'screening_errors': int((pool & (pred != y)).sum()),
             'screening_prediction_rows': len(safe), 'cells': cells, 'feasibility': feasibility,
             'all_feasible': all(r['feasible'] for r in feasibility),
             'estimate': estimate(config, len(safe)),
             'input_sha256': {p: sha256(root/p) for p in INPUTS},
             'code_sha256': {p: sha256(root/p) for p in CODE}}
    audit['initial_diagnostics'] = {
        rep: {s: {**score_predictions(logits.argmax(1)[split == s], logits.argmax(1)[split == s],
                                     y[split == s], env[split == s]),
                  'mean_max_softmax': float(torch.tensor(logits[split == s]).softmax(1).max(1).values.mean())}
              for s in ALLOWED}
        for rep, logits in initial.items()}
    return data, audit


def dense_loss(dw, db, base, xf, yf, xr, preservation, magnitude):
    old = base.logits(xf).detach()
    new = old + xf @ dw.T + db
    target = (F.cross_entropy(new, yf, reduction='none') -
              F.cross_entropy(old, yf, reduction='none')).mean()
    ref_old = base.logits(xr).detach()
    kl = F.kl_div(F.log_softmax(ref_old + xr @ dw.T + db, dim=1),
                  F.softmax(ref_old, dim=1), reduction='batchmean')
    return target + preservation*kl + magnitude*(dw.square().sum()+db.square().sum())


def fit_delta(base, xf, yf, ef, xr, method, preservation, config):
    _, _, mode, k, bias = method
    start = time.perf_counter()
    if k is not None:
        edited, details = repair(base, xf, yf, ef, xr, mode=mode, k=config['k'],
                                 preservation=preservation, magnitude=config['magnitude'],
                                 steps=config['steps'], lr=config['lr'], seed=0)
    else:
        dw = torch.zeros_like(base.weight, requires_grad=True)
        db = torch.zeros_like(base.bias, requires_grad=bias)
        optimizer = torch.optim.Adam([dw, db] if bias else [dw], lr=config['lr'])
        for _ in range(config['steps']):
            optimizer.zero_grad()
            loss = dense_loss(dw, db, base, xf, yf, xr, preservation, config['magnitude'])
            loss.backward()
            optimizer.step()
        edited = Head(base.weight+dw.detach(), base.bias+db.detach())
        details = {'columns': list(range(base.weight.shape[1])), 'bias_updated': bias}
    if not torch.isfinite(edited.weight).all() or not torch.isfinite(edited.bias).all():
        raise ValueError('Nonfinite fitted head; stopping')
    return edited.weight-base.weight, edited.bias-base.bias, {
        **details, 'fit_seconds': time.perf_counter()-start, 'optimizer_steps': config['steps'],
        'extra_column_gradient_passes': config['k'] if k is not None else 0}


def scaled_head(base, dw, db, alpha):
    # Exact M0, even if a fitted Delta has rounding/overflow issues.
    if alpha == 0:
        return Head(base.weight.clone(), base.bias.clone())
    return Head(base.weight+alpha*dw, base.bias+alpha*db)


def score_predictions(old, new, y, env):
    old, new = np.asarray(old) == y, np.asarray(new) == y
    groups = [(env == e) & (y == c) for e in sorted(set(env)) for c in sorted(set(y))
              if ((env == e) & (y == c)).any()]
    gains = [float((new[g].astype(float)-old[g].astype(float)).mean()) for g in groups]
    correct, broken = int(old.sum()), int((old & ~new).sum())
    return {'n': len(y), 'initial_correct': correct, 'broken': broken,
            'break_rate': broken/correct if correct else None,
            'macro_gain': float(np.mean(gains)) if gains else None,
            'accuracy': float(new.mean()) if len(y) else None,
            'groups': [{'environment': str(e), 'class': int(c), 'n': int(g.sum()),
                        'initial_correct': int(old[g].sum()), 'correct': int(new[g].sum())}
                       for e in sorted(set(env)) for c in sorted(set(y))
                       for g in [(env == e) & (y == c)] if g.any()]}


def select_candidate(candidates, m0_id):
    valid = [c for c in candidates if c['dev']['break_rate'] is not None
             and c['dev']['break_rate'] <= 0.01 and c['dev']['macro_gain'] > 0
             and np.isfinite(c['delta_norm'])]
    if not valid:
        return {'candidate_id': m0_id, 'reason': 'M0_no_strictly_positive_feasible_candidate'}
    winner = min(valid, key=lambda c: (-c['dev']['macro_gain'], c['dev']['broken'],
                                      c['delta_norm'], c['candidate_id']))
    return {'candidate_id': winner['candidate_id'], 'reason': 'positive_feasible',
            'tie_rule': 'gain desc, broken asc, full weight+bias Delta norm asc, stable ID asc'}


def create_output(root, output=None):
    parent = (root / 'artifacts/development_v2').resolve()
    path = Path(output).resolve() if output else parent / ('run-' + uuid.uuid4().hex)
    if parent not in path.parents:
        raise ValueError('Output must be a new child of artifacts/development_v2')
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def run(root, config, data, audit, output=None, config_path='configs/development_v2.json',
        engineering_smoke=False):
    """Only explicit CLI opt-in calls here. Audit is rerun by caller before entry."""
    validate_invocation(config, engineering_smoke)
    estimate(config, len(data['records']))
    if not audit['all_feasible']:
        raise ValueError('Incomplete seed; no partial repair execution')
    # Detect inputs changed between preflight and explicit execution.
    for p, digest in {**audit['input_sha256'], **audit['code_sha256']}.items():
        if sha256(root/p) != digest:
            raise ValueError(f'Input/code changed after preflight: {p}')
    out = create_output(root, output)
    write_json(out/'config.json', config)
    write_json(out/'preflight.json', audit)
    snapshot = out/'snapshot'
    snapshot.mkdir()
    for p in CODE:
        target = snapshot/p
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/p, target)
    shutil.copyfile(config_path, out/'source_config.json')
    records, xs, heads = data['records'], data['xs'], data['heads']
    y, env, split = data['y'], data['env'], data['split']
    ids = np.array([str(r['image_id']) for r in records])
    write_json(out/'non_test_records.json', records)
    np.savez_compressed(out/'initial.npz', image_ids=ids, y=y, environment=env, split=split,
                        concepts_logits=data['initial']['concepts'], visual_logits=data['initial']['visual'],
                        concepts_weight=heads['concepts'].weight.numpy(),
                        concepts_bias=heads['concepts'].bias.numpy(),
                        visual_weight=heads['visual'].weight.numpy(), visual_bias=heads['visual'].bias.numpy())
    target = torch.tensor(y, dtype=torch.long)
    env_index = torch.tensor([sorted(set(env)).index(e) for e in env])
    ref, dev = split == 'reference', split == 'dev'
    selections, feedbacks = [], []
    candidates_dir = out/'candidates'
    candidates_dir.mkdir()
    start = time.perf_counter()
    totals = {'fits': 0, 'candidate_scores': 0, 'fit_seconds': 0., 'score_seconds': 0.}
    with (out/'candidates.jsonl').open('w', encoding='utf-8') as stream:
        for ci, observed in enumerate(conditions(config)):
            for di, seed in enumerate(config['draw_seeds']):
                block = f's0-c{ci:02d}-d{di:02d}'
                idx = sample_feedback(data['initial']['concepts'].argmax(1), y, env,
                                      split == 'feedback_pool', observed, config['budget'], seed)
                feedbacks.append({'block': block, 'draw_seed': seed, 'environments': list(observed),
                                  'feedback_ids': ids[idx].tolist(),
                                  'shared_by': [m[0] for m in METHODS]})
                write_json(out/'feedback.json', feedbacks)
                cache = {}
                def record_candidate(cid, rep, dw, db, alpha, extra):
                    score_start = time.perf_counter()
                    edited = scaled_head(heads[rep], dw, db, alpha)
                    logits = data['initial'][rep].copy() if alpha == 0 else predict(edited, xs[rep])
                    old, new = data['initial'][rep].argmax(1), logits.argmax(1)
                    scores = {s: score_predictions(old[split == s], new[split == s],
                                                   y[split == s], env[split == s])
                              for s in ALLOWED}
                    scores['selected_feedback'] = score_predictions(old[idx], new[idx], y[idx], env[idx])
                    norm = float(torch.sqrt((alpha*dw).square().sum()+(alpha*db).square().sum()))
                    rec = {'candidate_id': cid, 'block': block, 'representation': rep,
                           'alpha': alpha, 'delta_norm': norm, 'dev': scores['dev'],
                           'scores': scores, **extra}
                    np.savez_compressed(candidates_dir/f'{cid}.npz', delta=(alpha*dw).numpy(),
                                        bias_delta=(alpha*db).numpy(), fitted_delta=dw.numpy(),
                                        fitted_bias_delta=db.numpy(), logits=logits, feedback_indices=idx)
                    rec['score_seconds'] = time.perf_counter()-score_start
                    rec['infeasible_reasons'] = (
                        (['undefined_break_rate'] if rec['dev']['break_rate'] is None else
                         ['break_rate_over_1_percent'] if rec['dev']['break_rate'] > .01 else []) +
                        (['nonpositive_gain'] if rec['dev']['macro_gain'] <= 0 else []))
                    stream.write(json.dumps(rec, allow_nan=False)+'\n')
                    stream.flush()
                    totals['candidate_scores'] += 1
                    totals['score_seconds'] += rec['score_seconds']
                    return rec
                for rep in heads:
                    record_candidate(f'{block}-M0_{rep}', rep, torch.zeros_like(heads[rep].weight),
                                     torch.zeros_like(heads[rep].bias), 0, {'method': f'M0_{rep}'})
                for method in METHODS:
                    name, rep, mode, k, _ = method
                    rows = []
                    for pi, preservation in enumerate(config['preservation']):
                        # q1 objectives identical; reuse exactly the same fitted Delta.
                        key = (rep, 'pooled' if len(observed) == 1 else mode, k, method[4], pi)
                        reused = key in cache
                        if not reused:
                            cache[key] = fit_delta(heads[rep], xs[rep][idx], target[idx], env_index[idx],
                                                   xs[rep][ref], method, preservation, config)
                            totals['fits'] += 1
                            totals['fit_seconds'] += cache[key][2]['fit_seconds']
                        dw, db, details = cache[key]
                        for ai, alpha in enumerate(config['alpha']):
                            rows.append(record_candidate(
                                f'{block}-{name}-p{pi:02d}-a{ai:02d}', rep, dw, db, alpha,
                                {'method': name, 'preservation': preservation, 'fit': details,
                                 'fit_reused_q1': reused, 'draw_seed': seed}))
                    selections.append({'block': block, 'method': name, **select_candidate(
                        rows, f'{block}-M0_{rep}')})
                    write_json(out/'selections.json', selections)
    overlaps = [{'block_a': a['block'], 'block_b': b['block'],
                 'shared_ids': sorted(set(a['feedback_ids']) & set(b['feedback_ids']))}
                for a, b in itertools.combinations(feedbacks, 2)]
    write_json(out/'feedback_overlap.json', overlaps)
    write_json(out/'completion.json', {**totals, 'wall_seconds': time.perf_counter()-start,
                                      'test_predictions': 0, 'device': 'cpu',
                                      'threads': config['threads'], 'complete': True,
                                      'scope': config['status'],
                                      'mode': config.get('mode', 'development')})
    return out
