"""Independent read-only verification. Never imports training/runner implementations."""
import argparse
import contextlib
import csv
import hashlib
from html.parser import HTMLParser
import io
import itertools
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

ALLOWED = {'train', 'feedback_pool', 'reference', 'dev'}
METHODS = ['concept_dense_bias_pooled', 'concept_dense_fixed_bias_pooled',
           'concept_sparse_pooled', 'concept_sparse_consistent', 'visual_dense_bias_pooled']
RTOL = ATOL = 1e-6


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, fn):
        start = time.perf_counter()
        try:
            details = fn()
            self.items.append({'name': name, 'status': 'pass',
                               'details': details, 'seconds': time.perf_counter()-start})
        except Exception as error:
            self.items.append({'name': name, 'status': 'fail', 'error_type': type(error).__name__,
                               'error': str(error), 'seconds': time.perf_counter()-start})

    def result(self):
        return {'passed': all(c['status'] == 'pass' for c in self.items),
                'checks': self.items, 'training_runs': 0, 'final_test_predictions': 0}


def compare_nested(actual, expected):
    if isinstance(actual, dict):
        require(set(actual) == set(expected), 'Metric keys differ')
        for key in actual:
            compare_nested(actual[key], expected[key])
    elif isinstance(actual, list):
        require(len(actual) == len(expected), 'Metric group lengths differ')
        for a, b in zip(actual, expected):
            compare_nested(a, b)
    elif isinstance(actual, float):
        require(np.isfinite(actual) and abs(actual-expected) <= 1e-12,
                f'Metric difference: {actual!r} vs {expected!r}')
    else:
        require(actual == expected, f'Metric difference: {actual!r} vs {expected!r}')


def metrics(old_pred, new_pred, labels, env):
    old, new = old_pred == labels, new_pred == labels
    groups, gains = [], []
    for e in sorted(set(env)):
        for c in sorted(set(labels)):
            mask = (env == e) & (labels == c)
            n = int(mask.sum())
            if n:
                before, after = int(old[mask].sum()), int(new[mask].sum())
                gains.append((after-before)/n)
                groups.append({'environment': str(e), 'class': int(c), 'n': n,
                               'initial_correct': before, 'correct': after})
    correct, broken = int(old.sum()), int((old & ~new).sum())
    return {'n': len(labels), 'initial_correct': correct, 'broken': broken,
            'break_rate': broken/correct if correct else None,
            'macro_gain': float(np.mean(gains)) if gains else None,
            'accuracy': float(new.mean()) if len(labels) else None, 'groups': groups}


def choose(rows, baseline):
    feasible = [r for r in rows if r['dev']['break_rate'] is not None
                and r['dev']['break_rate'] <= .01 and r['dev']['macro_gain'] > 0
                and np.isfinite(r['delta_norm'])]
    if not feasible:
        return baseline
    return sorted(feasible, key=lambda r: (-r['dev']['macro_gain'], r['dev']['broken'],
                                          r['delta_norm'], r['candidate_id']))[0]['candidate_id']


def numerical_difference(actual, expected, candidate):
    """The original 1e-6 test, with bounded actionable evidence, not a relaxed test."""
    require(actual.shape == expected.shape, f'Shape mismatch for {candidate}')
    require(np.isfinite(actual).all() and np.isfinite(expected).all(),
            f'Nonfinite numerical inputs: {candidate}')
    delta = np.abs(actual-expected)
    bad = ~np.isclose(actual, expected, rtol=RTOL, atol=ATOL)
    coords = np.argwhere(bad)
    examples = [{'candidate_id': candidate, 'coordinate': [int(i) for i in pos],
                 'reconstructed': float(actual[tuple(pos)]),
                 'saved': float(expected[tuple(pos)]),
                 'absolute_difference': float(delta[tuple(pos)]),
                 'allowed_difference': float(ATOL+RTOL*abs(expected[tuple(pos)]))}
                for pos in coords[:3]]
    margins = np.abs(expected[:, 0]-expected[:, 1])
    return {'candidate_id': candidate, 'elements': int(actual.size), 'bad_elements': int(bad.sum()),
            'max_abs': float(delta.max()), 'examples': examples,
            'argmax_differences': int((actual.argmax(1) != expected.argmax(1)).sum()),
            'minimum_saved_margin': float(margins.min()),
            'minimum_margin_on_bad_rows': float(margins[np.unique(coords[:, 0])].min()) if len(coords) else None}


def aggregate_numeric(results):
    return {'rtol': RTOL, 'atol': ATOL, 'candidates': len(results),
            'elements': sum(r['elements'] for r in results),
            'failing_candidates': sum(r['bad_elements'] > 0 for r in results),
            'bad_elements': sum(r['bad_elements'] for r in results),
            'maximum_absolute_difference': max((r['max_abs'] for r in results), default=0.),
            'argmax_differences': sum(r['argmax_differences'] for r in results),
            'minimum_saved_margin': min((r['minimum_saved_margin'] for r in results), default=None),
            'first_failures': [r for r in results if r['bad_elements']][:12]}


class Development:
    def __init__(self, root, run):
        self.root, self.run = Path(root), Path(run)

    def rows(self):
        rows = [json.loads(line) for line in (self.run/'candidates.jsonl').read_text().splitlines()]
        require(len({r['candidate_id'] for r in rows}) == len(rows), 'Duplicate candidate IDs')
        return rows

    def candidate(self, row):
        cid = row['candidate_id']
        require(Path(cid).name == cid and '/' not in cid and '\\' not in cid, 'Unsafe candidate ID')
        with np.load(self.run/'candidates'/f'{cid}.npz', allow_pickle=False) as cache:
            return {k: cache[k] for k in cache.files}

    def safe_initial(self):
        with np.load(self.run/'initial.npz', allow_pickle=False) as cache:
            values = {k: cache[k] for k in cache.files}
        require(set(values['split']).issubset(ALLOWED), 'Refusing to score out-of-scope predictions')
        manifest = read_json(self.root/'data/processed/metashift/manifest.json')
        safe = [r for r in manifest if r['split'] in ALLOWED]
        require(values['image_ids'].tolist() == [str(r['image_id']) for r in safe], 'Initial ID/order mismatch')
        for key, source in [('split', 'split'), ('environment', 'environment'), ('y', 'y')]:
            require(values[key].tolist() == [r[source] for r in safe], f'Initial {key} mismatch')
        return values

    def hashes(self):
        audit = read_json(self.run/'preflight.json')
        for path, expected in audit['input_sha256'].items():
            require(sha(self.root/path) == expected, f'Input hash mismatch: {path}')
        for path, expected in audit['code_sha256'].items():
            require(sha(self.run/'snapshot'/path) == expected, f'Archival code hash mismatch: {path}')
        return {'input_hashes': len(audit['input_sha256']), 'archival_code_hashes': len(audit['code_sha256'])}

    def counts(self):
        config = read_json(self.run/'config.json')
        rows = self.rows()
        feedback = read_json(self.run/'feedback.json')
        selections = read_json(self.run/'selections.json')
        blocks = list(itertools.chain.from_iterable(itertools.combinations(config['observed_environments'], q)
                                                   for q in config['coverage']))
        nblocks = len(blocks)*len(config['draw_seeds'])
        expected = nblocks*(2+5*len(config['preservation'])*len(config['alpha']))
        fits = (5*len(blocks)-sum(len(b) == 1 for b in blocks))*len(config['draw_seeds'])*len(config['preservation'])
        require(len(rows) == len(list((self.run/'candidates').glob('*.npz'))) == expected, 'Candidate count mismatch')
        require(len(feedback) == nblocks and len(selections) == nblocks*5, 'Block/selection count mismatch')
        complete = read_json(self.run/'completion.json')
        require(complete['complete'] and complete['fits'] == fits and complete['candidate_scores'] == expected,
                'Completion/count mismatch')
        require(complete['test_predictions'] == 0, 'Recorded test access')
        for f in feedback:
            blockrows = [r for r in rows if r['block'] == f['block']]
            require(set(r['method'] for r in blockrows) == set(METHODS+['M0_concepts', 'M0_visual']), 'Method matrix mismatch')
            require(len(blockrows) == 2+5*len(config['preservation'])*len(config['alpha']), 'Incomplete block')
        return {'fits': fits, 'scores': expected, 'selections': len(selections), 'blocks': nblocks}

    def isolation(self):
        initial = self.safe_initial()
        audit = read_json(self.run/'preflight.json')
        require(audit['isolation']['test_predictions'] == 0, 'Audit reports test access')
        require(read_json(self.run/'non_test_records.json') == [
            r for r in read_json(self.root/'data/processed/metashift/manifest.json') if r['split'] in ALLOWED],
            'Non-test records mismatch')
        return {'rows': len(initial['y']), 'splits': sorted(set(initial['split'])), 'test_predictions': 0}

    def finite_alpha0(self):
        initial, nzero = self.safe_initial(), 0
        for value in initial.values():
            if np.issubdtype(value.dtype, np.number):
                require(np.isfinite(value).all(), 'Nonfinite initial array')
        for row in self.rows():
            arr = self.candidate(row)
            for key, value in arr.items():
                require(np.isfinite(value).all(), f'Nonfinite {row["candidate_id"]}/{key}')
            require(arr['logits'].shape == (len(initial['y']), 2), 'Logit shape mismatch')
            if row['alpha'] == 0:
                require(np.array_equal(arr['logits'], initial[row['representation']+'_logits']), 'Alpha0 differs from M0')
                require(not arr['delta'].any() and not arr['bias_delta'].any(), 'Nonzero alpha0 Delta')
                nzero += 1
        return {'finite_candidates': len(self.rows()), 'exact_alpha0': nzero}

    def candidate_metrics(self, row, initial):
        arr = self.candidate(row)
        old = initial[row['representation']+'_logits'].argmax(1)
        new = arr['logits'].argmax(1)
        split, y, env = initial['split'], initial['y'], initial['environment']
        require(len(new) == len(y), 'Prediction row mismatch')
        scores = {s: metrics(old[split == s], new[split == s], y[split == s], env[split == s])
                  for s in sorted(ALLOWED)}
        idx = arr['feedback_indices']
        require(np.issubdtype(idx.dtype, np.integer) and len(set(idx.tolist())) == 4
                and ((idx >= 0) & (idx < len(y))).all(), 'Invalid feedback indices')
        require((split[idx] == 'feedback_pool').all(), 'Feedback outside pool')
        scores['selected_feedback'] = metrics(old[idx], new[idx], y[idx], env[idx])
        return scores, arr

    def metric_check(self):
        initial = self.safe_initial()
        total = 0
        for row in self.rows():
            scores, _ = self.candidate_metrics(row, initial)
            compare_nested(scores, row['scores'])
            compare_nested(scores['dev'], row['dev'])
            total += 1
        return {'all_scope_metrics_recomputed': total, 'dev_metrics_recomputed': total}

    def selection_check(self):
        initial = self.safe_initial()
        rows = []
        for row in self.rows():
            scores, arr = self.candidate_metrics(row, initial)
            norm = float(torch.sqrt(torch.tensor(arr['delta']).square().sum()+
                                    torch.tensor(arr['bias_delta']).square().sum()))
            require(norm == row['delta_norm'], f'Delta norm mismatch: {row["candidate_id"]}')
            rows.append({**row, 'dev': scores['dev'], 'delta_norm': norm})
        selections = read_json(self.run/'selections.json')
        require(len({(s['block'], s['method']) for s in selections}) == len(selections), 'Duplicate selections')
        for selection in selections:
            candidates = [r for r in rows if r['block'] == selection['block'] and r['method'] == selection['method']]
            require(len(candidates) > 0, 'Selection has no method candidates')
            baseline = f'{selection["block"]}-M0_{candidates[0]["representation"]}'
            require(choose(candidates, baseline) == selection['candidate_id'], f'Selection differs: {selection}')
        return {'selections_independently_recomputed': len(selections), 'tie_rule': 'gain desc, broken/norm/ID asc'}

    def numerical(self):
        initial = self.safe_initial()
        completion = read_json(self.run/'completion.json')
        torch.set_num_threads(completion['threads'])
        manifest = read_json(self.root/'data/processed/metashift/manifest.json')
        mask = np.array([r['split'] in ALLOWED for r in manifest])
        inputs, layers = {}, {}
        with np.load(self.root/'artifacts/features/metashift_clip.npz', allow_pickle=False) as cache:
            for rep in ('concepts', 'visual'):
                raw = cache[rep][mask]
                with np.load(self.root/f'artifacts/initial/{rep}_seed0.npz', allow_pickle=False) as saved:
                    x = (raw.astype(np.float32)-saved['mean'])/saved['scale']
                    alternate_x = (raw-saved['mean'])/saved['scale']
                    require(np.isfinite(x).all(), 'Nonfinite normalized X')
                    inputs[rep] = x
                    require(np.array_equal(initial[rep+'_weight'], saved['weight']) and
                            np.array_equal(initial[rep+'_bias'], saved['bias']), 'Saved initial head differs')
                    w, b = initial[rep+'_weight'], initial[rep+'_bias']
                    with torch.no_grad():
                        baseline = (torch.tensor(x) @ torch.tensor(w).T+torch.tensor(b)).numpy()
                    layers[rep] = {'raw_dtype': str(raw.dtype), 'x_dtype': str(x.dtype),
                                   'mean_dtype': str(saved['mean'].dtype), 'scale_dtype': str(saved['scale'].dtype),
                                   'x_shape': list(x.shape), 'x_strides': list(x.strides),
                                   'x_c_contiguous': bool(x.flags.c_contiguous),
                                   'x_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
                                   'cast_before_standardization_equal_to_raw_path': bool(np.array_equal(x, alternate_x)),
                                   'cast_path_max_difference': float(np.max(np.abs(x-alternate_x))),
                                   'initial_torch': numerical_difference(baseline, initial[rep+'_logits'], 'initial_'+rep)}
        torch_results, numpy_results, order_evidence = [], [], []
        roundtrip_exact = True
        for row in self.rows():
            arr, rep, cid = self.candidate(row), row['representation'], row['candidate_id']
            x, w, b = inputs[rep], initial[rep+'_weight'], initial[rep+'_bias']
            require(np.array_equal(arr['delta'], row['alpha']*arr['fitted_delta']) and
                    np.array_equal(arr['bias_delta'], row['alpha']*arr['fitted_bias_delta']),
                    f'Fitted/scaled Delta differs: {cid}')
            nw, nb = w+arr['delta'], b+arr['bias_delta']
            tw = torch.tensor(w)+torch.tensor(arr['delta'])
            tb = torch.tensor(b)+torch.tensor(arr['bias_delta'])
            roundtrip_exact &= bool(np.array_equal(nw, tw.numpy()) and np.array_equal(nb, tb.numpy()))
            with torch.no_grad():
                reconstructed = (torch.tensor(x) @ tw.T+tb).numpy()
            np_logits = x @ nw.T+nb
            tr = numerical_difference(reconstructed, arr['logits'], cid)
            nr = numerical_difference(np_logits, arr['logits'], cid)
            torch_results.append(tr)
            numpy_results.append(nr)
            if nr['bad_elements'] and len(order_evidence) < 6:
                # Explicit comparison of fixed X/weights: layout, split algebra, and backend.
                c_layout = np.ascontiguousarray(x) @ np.ascontiguousarray(nw.T)+nb
                f_layout = np.asfortranarray(x) @ np.asfortranarray(nw.T)+nb
                split_order = (x @ w.T+b)+(x @ arr['delta'].T+arr['bias_delta'])
                with torch.no_grad():
                    torch_split = ((torch.tensor(x) @ torch.tensor(w).T+torch.tensor(b))+
                                   (torch.tensor(x) @ torch.tensor(arr['delta']).T+torch.tensor(arr['bias_delta']))).numpy()
                order_evidence.append({'candidate_id': cid, 'weights_dtype': str(nw.dtype),
                    'bias_dtype': str(nb.dtype), 'weights_strides': list(nw.strides),
                    'torch_weights_strides_elements': list(tw.stride()),
                    'numpy_and_torch_added_weights_exact': bool(np.array_equal(nw, tw.numpy())),
                    'numpy_and_torch_added_bias_exact': bool(np.array_equal(nb, tb.numpy())),
                    'canonical_torch_vs_saved': tr, 'numpy_vs_saved': nr,
                    'numpy_c_layout_vs_saved': numerical_difference(c_layout, arr['logits'], cid),
                    'numpy_f_layout_vs_saved': numerical_difference(f_layout, arr['logits'], cid),
                    'numpy_split_algebra_vs_saved': numerical_difference(split_order, arr['logits'], cid),
                    'torch_split_algebra_vs_saved': numerical_difference(torch_split, arr['logits'], cid)})
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            np.show_config()
        return {'canonical_torch': aggregate_numeric(torch_results),
                'numpy_same_algebra': aggregate_numeric(numpy_results),
                'scaled_delta_and_added_head_checks': bool(roundtrip_exact),
                'normalization_and_initial_layers': layers, 'representative_order_and_layout': order_evidence,
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
                            'torch_threads': torch.get_num_threads(), 'torch_build': torch.__config__.show(),
                            'numpy_build': stream.getvalue()},
                'limitation': 'Runtime build metadata was not captured by the original run; current matching paths are evidence, not proof of historical library identity.'}


def verify_development(root, run):
    v, checks = Development(root, run), Checks()
    for name, fn in [('hashes', v.hashes), ('counts', v.counts), ('isolation', v.isolation),
                     ('finite_alpha0', v.finite_alpha0), ('all_metrics', v.metric_check),
                     ('all_selections', v.selection_check)]:
        checks.add(name, fn)
    holder = {}
    def numerical():
        holder.update(v.numerical())
        return holder
    checks.add('numeric_diagnostics', numerical)
    def gate(key):
        require(key in holder, 'Numeric diagnostics unavailable')
        summary = holder[key]
        require(summary['bad_elements'] == 0, json.dumps(summary, allow_nan=False))
        return summary
    checks.add('canonical_torch_original_1e-6', lambda: gate('canonical_torch'))
    checks.add('numpy_original_1e-6', lambda: gate('numpy_same_algebra'))
    return checks.result()


class HTMLInspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.images, self.selections = [], [], []
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'section':
            self.ids.append(attrs.get('data-pair'))
        if tag == 'img':
            self.images.append(attrs.get('src'))
        if tag == 'option':
            self.selections.append(attrs.get('value'))


class Alignment:
    def __init__(self, root, run):
        self.root, self.run = Path(root), Path(run)
        self.private, self.blind = self.run/'private', self.run/'blind'

    def plan(self):
        return read_json(self.private/'sampling_manifest.json')

    def plan_hash(self):
        # token(plan) hashes the argument tuple, represented as a one-element
        # JSON array, not the indented manifest file or the page source.
        plan = self.plan()
        digest = hashlib.sha256(json.dumps((plan,), ensure_ascii=False).encode('utf-8')).hexdigest()
        require(digest == read_json(self.private/'audit.json')['plan_sha256'], 'Sampling plan hash mismatch')
        return {'plan_sha256': digest, 'pairs': len(plan)}

    def hashes(self):
        audit = read_json(self.private/'audit.json')
        for path, expected in audit['input_sha256'].items():
            require(sha(self.root/path) == expected, f'Alignment input changed: {path}')
        for path, expected in audit['code_sha256'].items():
            require(sha(self.private/'snapshot'/path) == expected, f'Alignment archive changed: {path}')
        return {'input_hashes': len(audit['input_sha256']), 'archival_code_hashes': len(audit['code_sha256']),
                'working_code_matches_export': {p: sha(self.root/p) == h for p, h in audit['code_sha256'].items()}}

    def sampling(self):
        plan, config = self.plan(), read_json(self.private/'config.json')
        records = read_json(self.root/'data/processed/metashift/manifest.json')
        concepts = read_json(self.root/'configs/concepts.json')['concepts']
        mask = np.array([r['split'] in ('train', 'dev') for r in records])
        safe = [r for r in records if r['split'] in ('train', 'dev')]
        with np.load(self.root/'artifacts/features/metashift_clip.npz', allow_pickle=False) as cache:
            require(cache['image_ids'].tolist() == [r['image_id'] for r in records], 'Cache row mismatch')
            scores = cache['concepts'][mask].astype(np.float32)
        require(np.isfinite(scores).all(), 'Nonfinite train/dev scores')
        require(len(concepts) == 64 and len(plan) == 384 and len({p['pair_id'] for p in plan}) == 384, 'Pair schema/count mismatch')
        def token(*parts):
            return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode('utf-8')).hexdigest()
        rebuilt = []
        for ci, concept in enumerate(concepts):
            group = [p for p in plan if p['concept_index'] == ci]
            require(len(group) == len({p['image_id'] for p in group}) == 6, 'Concept duplicates/count mismatch')
            for split, ntop, nr in [('train', 2, 2), ('dev', 1, 1)]:
                pool = [i for i, r in enumerate(safe) if r['split'] == split]
                top = sorted(pool, key=lambda i: (-float(scores[i, ci]), str(safe[i]['image_id'])))[:ntop]
                remaining = sorted(set(pool)-set(top), key=lambda i: str(safe[i]['image_id']))
                random = np.random.default_rng(int(token(config['seed'], ci, split)[:16], 16)).choice(remaining, nr, replace=False)
                for stratum, indices in [('top', top), ('random', random)]:
                    for i in indices:
                        r = safe[i]
                        rebuilt.append({'pair_id': 'p_'+token(config['seed'], ci, str(r['image_id']))[:24],
                            'concept': concept, 'concept_index': ci, 'image_id': str(r['image_id']),
                            'split': split, 'stratum': stratum, 'score': float(scores[i, ci]),
                            'source_path': r['path'], 'source_sha256': r['sha256'],
                            'image_alias': 'i_'+token(config['seed'], str(r['image_id']))[:24]+Path(r['path']).suffix.lower()})
        rebuilt.sort(key=lambda p: token(config['seed'], 'blind_order', p['pair_id']))
        require(rebuilt == plan, 'Independent sampling differs')
        return {'pairs': 384, 'concepts': 64, 'retained_rows': len(safe), 'excluded_rows': int((~mask).sum()),
                'strata_per_concept': [{'split': s, 'stratum': t, 'n': n} for s, t, n in
                                      [('train', 'top', 2), ('train', 'random', 2), ('dev', 'top', 1), ('dev', 'random', 1)]]}

    def images(self):
        aliases = {}
        for pair in self.plan():
            require(pair['split'] in ('train', 'dev'), 'Out-of-scope material')
            alias = pair['image_alias']
            require(Path(alias).name == alias and '/' not in alias and '\\' not in alias, 'Unsafe alias')
            require(sha(self.blind/'images'/alias) == pair['source_sha256'], f'Copied image differs: {alias}')
            aliases[alias] = pair['source_sha256']
        return {'unique_original_copies': len(aliases), 'hashes_match': True}

    def blind_schema(self):
        plan = self.plan()
        expected = [{'pair_id': p['pair_id'], 'concept': p['concept'], 'image': '../images/'+p['image_alias']} for p in plan]
        for name in ('rater_1', 'rater_2'):
            folder = self.blind/name
            require(read_json(folder/'pairs.json') == expected, 'Blind pairs differ or contain extra fields')
            text = (folder/'index.html').read_text(encoding='utf-8')
            parsed = HTMLInspect()
            parsed.feed(text)
            require(parsed.ids == [p['pair_id'] for p in expected], 'HTML pair order/count differs')
            require(parsed.images == [p['image'] for p in expected], 'HTML image paths differ')
            require(set(parsed.selections) == {'', 'present', 'absent', 'cannot_judge'}, 'Response options differ')
            for p in expected:
                require((folder/p['image']).is_file(), 'Missing relative image target')
            for field in ('image_id', 'source_path', 'stratum', 'score', 'environment', 'feedback_indices'):
                require(field not in text, f'Blind HTML contains forbidden field {field}')
            require('../private/' not in text, 'Blind page links to private data')
            with (folder/'annotations.csv').open(newline='', encoding='utf-8-sig') as stream:
                reader = csv.DictReader(stream)
                require(reader.fieldnames == ['pair_id', 'response', 'notes'], 'CSV schema differs')
                answers = list(reader)
            require([r['pair_id'] for r in answers] == [p['pair_id'] for p in expected], 'CSV pairs differ')
            require(all(not r['response'] and not r['notes'] for r in answers), 'Expected unannotated material')
        return {'pairs_per_copy': len(expected), 'copies': 2, 'responses_filled': 0,
                'browser_interaction': 'NOT_CHECKED; file URL tool limitation is not a browser acceptance'}

    def evidence(self):
        complete = read_json(self.private/'completion.json')
        require(complete['complete'] and complete['responses_filled'] == 0, 'Completion state differs')
        require(complete['training_runs'] == complete['test_predictions'] == 0, 'Unexpected training/test access')
        return {'status': complete['status'], 'legacy_verification_script_executed': False,
                'page_security': 'Legacy/current page security is not certified by structural validation; separate Worker owns fixes.'}


def verify_alignment(root, run):
    v, checks = Alignment(root, run), Checks()
    for name, fn in [('hashes', v.hashes), ('plan_hash', v.plan_hash),
                     ('independent_sampling', v.sampling), ('original_image_hashes', v.images),
                     ('blind_schema_html_csv', v.blind_schema), ('completion', v.evidence)]:
        checks.add(name, fn)
    return checks.result()


def emit(result, evidence_dir=None, root=Path('.')):
    # stdout is the default; opt-in output is exclusive and confined to the new evidence tree.
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if evidence_dir:
        parent = (Path(root)/'artifacts/verification').resolve()
        dest = Path(evidence_dir).resolve()
        require(parent in dest.parents, 'Evidence must be a new child of artifacts/verification')
        dest.mkdir(parents=True, exist_ok=False)
        with (dest/'result.json').open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
    return 0 if result['passed'] else 1


def cli(kind):
    parser = argparse.ArgumentParser(description='Independent verification; read-only stdout by default; no training/test scoring.')
    parser.add_argument('--run', required=True)
    parser.add_argument('--root', default='.')
    parser.add_argument('--evidence-dir', help='Optional new exclusive directory under artifacts/verification')
    args = parser.parse_args()
    try:
        if args.evidence_dir:
            require(not Path(args.evidence_dir).exists(), 'Evidence directory already exists; refusing overwrite')
        fn = verify_development if kind == 'development' else verify_alignment
        return emit(fn(Path(args.root), Path(args.run)), args.evidence_dir, Path(args.root))
    except Exception as error:
        print(json.dumps({'passed': False, 'entry_error': str(error), 'error_type': type(error).__name__}))
        return 1
