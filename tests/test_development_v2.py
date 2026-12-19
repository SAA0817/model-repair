import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from repairlab.core import Head
import repairlab.development_v2 as d


CONFIG = json.loads(Path('configs/development_v2.json').read_text())
SMOKE = json.loads(Path('configs/development_v2_smoke.json').read_text())


class DevelopmentV2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def fixture(self, root, insufficient=False):
        records, values = [], []
        for split in d.ALLOWED:
            for e in CONFIG['observed_environments']:
                for y in (0, 1):
                    for j in range(2 if split == 'feedback_pool' else 1):
                        records.append({'image_id': str(len(records)), 'split': split,
                                        'environment': e, 'contexts': [e], 'y': y})
                        # Feedback deliberately incorrect; other splits correct.
                        sign = 1 if split == 'feedback_pool' else -1
                        if insufficient and e == 'wall' and y == 0:
                            sign = -1
                        values.append([sign*(2*y-1), 0., 0., 0.])
        records.append({'image_id': 'TEST_SENTINEL', 'split': 'test_unseen',
                        'environment': 'bed', 'contexts': ['bed'], 'y': 0})
        values.append([float('nan')]*4)
        for p in set(d.CODE+d.INPUTS):
            (root/p).parent.mkdir(parents=True, exist_ok=True)
            (root/p).write_text('{}')
        (root/d.INPUTS[0]).write_text(json.dumps(records))
        provenance = {'manifest_sha256': d.sha256(root/d.INPUTS[0]),
                      'concepts_sha256': d.sha256(root/'configs/concepts.json')}
        (root/d.INPUTS[2]).write_text(json.dumps(provenance))
        np.savez(root/d.INPUTS[1], image_ids=np.array([r['image_id'] for r in records]),
                 concepts=np.array(values, np.float32), visual=np.array(values, np.float32))
        for rep in ('concepts', 'visual'):
            np.savez(root/f'artifacts/initial/{rep}_seed0.npz',
                     weight=np.array([[1., 0., 0., 0.], [-1., 0., 0., 0.]], np.float32),
                     bias=np.zeros(2, np.float32), mean=np.zeros(4, np.float32),
                     scale=np.ones(4, np.float32), **provenance)

    def test_preflight_sentinel_never_reaches_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            original = d.predict
            seen = []
            def spy(head, x):
                self.assertTrue(torch.isfinite(x).all())
                seen.append(len(x))
                return original(head, x)
            with patch.object(d, 'predict', side_effect=spy), patch.object(d, 'fit_delta', side_effect=AssertionError):
                data, audit = d.preflight(root, CONFIG)
            self.assertEqual(seen, [40, 40])
            self.assertEqual(audit['isolation']['excluded_rows'], 1)
            self.assertTrue(audit['all_feasible'])
            self.assertEqual(len(audit['feasibility']), 10)
            self.assertNotIn('TEST_SENTINEL', [r['image_id'] for r in data['records']])
            self.assertFalse((root/'artifacts/development_v2').exists())
            with self.assertRaises(ValueError):
                d.isolate([{'split': 'feedback', 'image_id': '1'}], {'concepts': np.zeros((1, 4))})

    def test_insufficient_errors_all_ten_audited_and_no_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, insufficient=True)
            data, audit = d.preflight(root, CONFIG)
            self.assertEqual(len(audit['feasibility']), 10)
            self.assertFalse(audit['all_feasible'])
            with self.assertRaisesRegex(ValueError, 'Incomplete seed'):
                d.run(root, CONFIG, data, audit)
            self.assertFalse((root/'artifacts/development_v2').exists())

    def test_unique_directory_and_candidate_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/'artifacts/development_v2/fixed'
            d.create_output(root, output)
            (output/'keep').write_text('preserve')
            with self.assertRaises(FileExistsError):
                d.create_output(root, output)
            self.assertEqual((output/'keep').read_text(), 'preserve')
            with self.assertRaises(ValueError):
                d.create_output(root, root/'artifacts/pilot')
        self.assertEqual(d.estimate(CONFIG)['candidate_scores'], 3100)
        self.assertEqual(d.estimate(CONFIG)['fits'], 690)
        cfg = copy.deepcopy(CONFIG)
        cfg['max_candidates'] = 3099
        with self.assertRaisesRegex(ValueError, 'budget exceeded'):
            d.estimate(cfg)

    def test_modes_are_explicit_and_normal_defaults_stay_strict(self):
        d.validate_invocation(CONFIG)
        d.validate_invocation(SMOKE, True)
        for cfg, flag in ((CONFIG, True), (SMOKE, False)):
            with self.assertRaises(ValueError):
                d.validate_invocation(cfg, flag)
        for change in ({'draw_seeds': [20261115]}, {'coverage': [1]},
                       {'execution_conditions': [['wall'], ['wall', 'window']]},
                       {'status': d.SMOKE_STATUS}, {'mode': 'unknown'}):
            with self.assertRaises(ValueError):
                d.estimate({**CONFIG, **change})
        self.assertEqual(len(d.conditions(CONFIG)), 10)
        self.assertEqual(d.estimate(CONFIG)['fits'], 690)

    def test_smoke_subset_counts_and_invalid_conditions(self):
        self.assertEqual(d.conditions(SMOKE), [('wall',), ('wall', 'window')])
        counts = d.estimate(SMOKE)
        self.assertEqual((counts['fits'], counts['candidate_scores'],
                          counts['optimizer_steps'], counts['extra_column_gradient_passes']),
                         (9, 34, 1440, 12))
        invalid = [[['wall'], ['wall', 'wall']], [['bed'], ['wall', 'window']],
                   [['wall'], ['window']], [['wall', 'window'], ['window', 'wall']],
                   [['wall']], [['wall'], ['wall', 'window', 'ground']],
                   [['wall'], ['wall', 2]], ['wall', ['wall', 'window']]]
        for selected in invalid:
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                d.estimate({**SMOKE, 'execution_conditions': selected})
        for change in ({'max_fits': 8}, {'max_fits': 21}, {'max_candidates': 33},
                       {'max_candidates': 81}, {'status': CONFIG['status']},
                       {'draw_seeds': [1, 2]}, {'alpha': [0., 1.]}):
            with self.assertRaises(ValueError):
                d.estimate({**SMOKE, **change})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            _, audit = d.preflight(root, SMOKE)
            self.assertEqual(len(audit['feasibility']), 10)
            self.assertEqual(len(audit['execution_conditions']), 2)
            self.assertEqual(audit['status'], d.SMOKE_STATUS)

    def test_nonfinite_predictions_hard_fail(self):
        base = Head(torch.ones(2, 4), torch.zeros(2))
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            d.predict(base, torch.full((1, 4), float('nan')))

    def test_bias_has_gradient_and_really_updates_alpha_zero_exact(self):
        base = Head(torch.zeros(2, 4), torch.zeros(2))
        xf = torch.zeros(4, 4)
        yf = torch.ones(4, dtype=torch.long)
        ef = torch.zeros(4, dtype=torch.long)
        dw = torch.zeros_like(base.weight, requires_grad=True)
        db = torch.zeros_like(base.bias, requires_grad=True)
        loss = d.dense_loss(dw, db, base, xf, yf, xf, 1., .01)
        gradient = torch.autograd.grad(loss, db)[0]
        self.assertGreater(float(gradient.norm()), 0)
        cfg = {**CONFIG, 'steps': 4}
        dw, db, _ = d.fit_delta(base, xf, yf, ef, xf, d.METHODS[0], 1., cfg)
        self.assertGreater(float(db.norm()), 0)
        _, frozen_db, _ = d.fit_delta(base, xf, yf, ef, xf, d.METHODS[1], 1., cfg)
        self.assertTrue(torch.equal(frozen_db, torch.zeros_like(frozen_db)))
        edited = d.scaled_head(base, dw, db, 0)
        self.assertTrue(torch.equal(edited.logits(xf), base.logits(xf)))

    def test_selection_ties_positive_gate_and_m0(self):
        def row(cid, gain=.1, broken=0, norm=1, rate=0.):
            return {'candidate_id': cid, 'dev': {'macro_gain': gain, 'broken': broken,
                                               'break_rate': rate}, 'delta_norm': norm}
        rows = [row('z'), row('a'), row('b', norm=2),
                row('bad', gain=.9, rate=.02), row('broken', broken=1)]
        self.assertEqual(d.select_candidate(rows, 'M0')['candidate_id'], 'a')
        for rows in ([row('zero', gain=0)], [row('negative', gain=-1)],
                     [row('undefined', rate=None)], []):
            self.assertEqual(d.select_candidate(rows, 'M0')['candidate_id'], 'M0')

    def test_synthetic_output_recomputable_and_q1_reuses_exact_fit(self):
        # No real features or repair experiments: synthetic data and deterministic fit stub.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            data, audit = d.preflight(root, CONFIG)
            def fake_fit(base, *args):
                return torch.zeros_like(base.weight), torch.zeros_like(base.bias), {
                    'fit_seconds': 0., 'optimizer_steps': 0}
            with patch.object(d, 'conditions', return_value=[('wall',)]), \
                 patch.object(d, 'fit_delta', side_effect=fake_fit) as fitter:
                out = d.run(root, CONFIG, data, audit,
                            config_path=root/'configs/development_v2.json')
            # Four actual fits per preservation/block, not five: q1 sparse reuse.
            self.assertEqual(fitter.call_count, 4*3*5)
            rows = [json.loads(s) for s in (out/'candidates.jsonl').read_text().splitlines()]
            with np.load(out/'initial.npz') as initial:
                for row in rows:
                    with np.load(out/'candidates'/f'{row["candidate_id"]}.npz') as candidate:
                        m = initial['split'] == 'dev'
                        score = d.score_predictions(initial[f'{row["representation"]}_logits'][m].argmax(1),
                                                    candidate['logits'][m].argmax(1),
                                                    initial['y'][m], initial['environment'][m])
                        self.assertEqual(score, row['dev'])
                        if row['alpha'] == 0:
                            np.testing.assert_array_equal(candidate['logits'],
                                                          initial[f'{row["representation"]}_logits'])
            consistent = [r for r in rows if r['method'] == 'concept_sparse_consistent']
            self.assertTrue(all(r['fit_reused_q1'] for r in consistent))
            self.assertEqual(json.loads((out/'completion.json').read_text())['test_predictions'], 0)
            feedback = json.loads((out/'feedback.json').read_text())
            self.assertTrue(all(len(r['shared_by']) == 5 and len(set(r['feedback_ids'])) == 4
                                for r in feedback))
            self.assertTrue((out/'feedback_overlap.json').exists())


if __name__ == '__main__':
    unittest.main()
