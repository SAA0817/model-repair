import sys
from pathlib import Path
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_splits import prepare
from repairlab.core import Head, objective, repair, sample_feedback, metrics


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.x = torch.randn(24, 6)
        self.y = torch.arange(24) % 2
        self.head = Head(torch.randn(2, 6), torch.randn(2))

    def test_single_environment_objectives_and_repairs_agree(self):
        env = torch.zeros(24, dtype=torch.long)
        delta = torch.randn(2, 6, requires_grad=True)
        a = objective(delta, self.head, self.x, self.y, env, self.x, 'pooled')
        b = objective(delta, self.head, self.x, self.y, env, self.x, 'consistent')
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, delta)[0], torch.autograd.grad(b, delta)[0])
        a, _ = repair(self.head, self.x, self.y, env, self.x, 'pooled', k=2, steps=12)
        b, _ = repair(self.head, self.x, self.y, env, self.x, 'consistent', k=2, steps=12)
        torch.testing.assert_close(a.weight, b.weight)
        self.assertLessEqual(int(((a.weight-self.head.weight).norm(dim=0) > 0).sum()), 2)

    def test_rotation_preserves_logits(self):
        q, _ = torch.linalg.qr(torch.randn(6, 6))
        rotated = Head(self.head.weight@q.T, self.head.bias)
        torch.testing.assert_close(self.head.logits(self.x), rotated.logits(self.x@q.T))

    def test_feedback_does_not_replace_or_reduce_budget(self):
        labels = np.tile([0, 1], 10)
        env = np.array(['a']*10+['b']*10)
        result = sample_feedback(1-labels, labels, env, np.ones(20, bool), ['a', 'b'], 16, 0)
        self.assertEqual(len(set(result)), 16)
        with self.assertRaises(ValueError):
            sample_feedback(1-labels, labels, env, np.ones(20, bool), ['a'], 16, 0)

    def test_duplicate_tags_cannot_leak_held_out_context(self):
        records = [{'image_id': str(i), 'pixel_sha256': str(i), 'label': ['cat','dog'][i%2],
                    'contexts': ['wall']} for i in range(40)]
        records.append({'image_id': 'alias', 'pixel_sha256': '0', 'label': 'cat', 'contexts': ['bed']})
        config = {'seed': 1, 'classes': ['cat','dog'], 'held_out_environments': ['bed'],
                  'observed_environments': ['wall'],
                  'fractions_observed': {'train': .4, 'feedback_pool': .3, 'dev': .3},
                  'fractions_held_out': {'train': .4, 'test_unseen': .6},
                  'fractions_non_target': {'train': .4, 'test_non_target': .6}}
        result, audit = prepare(records, config)
        duplicate = next(r for r in result if r['pixel_sha256'] == '0')
        self.assertIn(duplicate['split'], ['train','test_unseen'])
        self.assertEqual(audit['duplicate_images_removed'], 1)

    def test_reviewed_near_duplicates_union_contexts(self):
        records = [{'image_id': str(i), 'pixel_sha256': str(i), 'label': ['cat','dog'][i%2],
                    'contexts': ['wall']} for i in range(40)]
        records[2]['contexts'] = ['bed']
        config = {'seed': 1, 'classes': ['cat','dog'], 'held_out_environments': ['bed'],
                  'observed_environments': ['wall'],
                  'fractions_observed': {'train': .4, 'feedback_pool': .3, 'dev': .3},
                  'fractions_held_out': {'train': .4, 'test_unseen': .6},
                  'fractions_non_target': {'train': .4, 'test_non_target': .6}}
        result, _ = prepare(records, config, [('0','2')])
        merged = next(r for r in result if '0' in r['duplicate_ids'])
        self.assertEqual(merged['duplicate_ids'], ['0','2'])
        self.assertEqual(set(merged['contexts']), {'wall','bed'})
        self.assertIn(merged['split'], ['train','test_unseen'])

    def test_break_rate_uses_initially_correct_denominator(self):
        base = Head(torch.tensor([[1.],[-1.]]), torch.zeros(2))
        edited = Head(-base.weight, base.bias)
        result = metrics(base, edited, torch.tensor([[1.],[1.],[-1.]]),
                         torch.tensor([0,1,1]), torch.zeros(3, dtype=torch.long))
        self.assertEqual(result['break_rate'], 1.)


if __name__ == '__main__':
    unittest.main()
