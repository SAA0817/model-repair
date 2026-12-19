import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from repairlab.verification import Alignment, Checks, choose, emit, metrics, numerical_difference


class VerificationToolTests(unittest.TestCase):
    def test_plan_hash_fixed_fixture_unicode_order_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp)/'private'
            private.mkdir()
            manifest, audit = private/'sampling_manifest.json', private/'audit.json'
            verifier = Alignment(tmp, tmp)
            manifest.write_text('[]', encoding='utf-8')
            audit.write_text(json.dumps({'plan_sha256':
                'cf1cbb66a638b4860a516671fb74850e6ccf787fe6c4c8d29e9c04efe880bd05'}), encoding='utf-8')
            self.assertEqual(verifier.plan_hash()['pairs'], 0)
            # Explicit byte fixture: object insertion order is significant,
            # list wrapping and default separators are part of the formula.
            plan = [{'b': '猫', 'a': 1}, {'a': 2}]
            expected = hashlib.sha256(b'[[{"b": "\xe7\x8c\xab", "a": 1}, {"a": 2}]]').hexdigest()
            manifest.write_text(json.dumps(plan, ensure_ascii=True, indent=2), encoding='utf-8')
            audit.write_text(json.dumps({'plan_sha256': expected}), encoding='utf-8')
            self.assertEqual(verifier.plan_hash()['plan_sha256'], expected)
            manifest.write_text(json.dumps(list(reversed(plan))), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Sampling plan hash mismatch'):
                verifier.plan_hash()
            manifest.write_text(json.dumps([{'a': 1, 'b': '猫'}, {'a': 2}]), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Sampling plan hash mismatch'):
                verifier.plan_hash()

    def test_stdout_default_is_repeatable_read_only_and_legal_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'existing').write_text('preserve')
            before = sorted(p.relative_to(root) for p in root.rglob('*'))
            for _ in range(2):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    code = emit({'passed': True, 'checks': [{'strata': [{'split': 'train', 'n': 2}]}]}, root=root)
                self.assertEqual(code, 0)
                self.assertTrue(json.loads(stream.getvalue())['passed'])
            self.assertEqual(before, sorted(p.relative_to(root) for p in root.rglob('*')))
            self.assertEqual((root/'existing').read_text(), 'preserve')

    def test_explicit_evidence_exclusive_and_failed_result_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/'artifacts/verification/unique'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(emit({'passed': False}, dest, root), 1)
                before = (dest/'result.json').read_bytes()
                with self.assertRaises(FileExistsError):
                    emit({'passed': True}, dest, root)
            self.assertEqual(before, (dest/'result.json').read_bytes())

    def test_checks_do_not_short_circuit(self):
        checks = Checks()
        checks.add('bad', lambda: 1/0)
        checks.add('good', lambda: {'safe': True})
        result = checks.result()
        self.assertFalse(result['passed'])
        self.assertEqual([x['status'] for x in result['checks']], ['fail', 'pass'])
        json.dumps(result, allow_nan=False)

    def test_numeric_failure_evidence_retains_original_threshold(self):
        saved = np.array([[0., 2.], [1., -1.]], np.float32)
        actual = saved.copy()
        actual[0, 0] = 3e-6
        details = numerical_difference(actual, saved, 'synthetic_candidate')
        self.assertEqual(details['bad_elements'], 1)
        self.assertEqual(details['examples'][0]['coordinate'], [0, 0])
        self.assertEqual(details['examples'][0]['candidate_id'], 'synthetic_candidate')
        self.assertEqual(details['examples'][0]['saved'], 0.)
        self.assertEqual(details['examples'][0]['allowed_difference'], 1e-6)
        self.assertEqual(details['argmax_differences'], 0)

    def test_independent_metrics_and_selection_ties(self):
        result = metrics(np.array([0, 1, 0]), np.array([1, 1, 0]),
                         np.array([0, 1, 1]), np.array(['a', 'a', 'b']))
        self.assertEqual(result['broken'], 1)
        self.assertEqual(result['initial_correct'], 2)
        self.assertEqual(result['break_rate'], .5)
        def row(cid, gain=.2, broken=0, norm=1, rate=0.):
            return {'candidate_id': cid, 'dev': {'macro_gain': gain, 'broken': broken, 'break_rate': rate},
                    'delta_norm': norm}
        self.assertEqual(choose([row('b'), row('a'), row('c', broken=1),
                                 row('d', norm=2), row('bad', gain=1, rate=.02)], 'M0'), 'a')
        self.assertEqual(choose([row('zero', gain=0), row('undefined', rate=None)], 'M0'), 'M0')


if __name__ == '__main__':
    unittest.main()
