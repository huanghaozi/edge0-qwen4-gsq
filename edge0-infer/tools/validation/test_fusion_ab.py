import json
from pathlib import Path
import tempfile
import unittest

from fusion_ab import audit, profile_rows, window


class FusionTests(unittest.TestCase):
    def test_profile_keeps_unknown_and_separates_tp(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            d = Path(tmp)
            lines = ['gsq-profile phase=decode op=QWEN4_FUSION calls=1687',
                     'gsq-profile phase=unknown op=CUSTOM calls=7']
            self.assertEqual(profile_rows(d, 'exact', lines), 1687)
            self.assertIn('exact,unknown,CUSTOM,7', (d/'ops.csv').read_text())

    def test_mixups_rejected(self):
        row = dict(type='run', input_ids=[1]*627, input_count=627, warmup=10, decode_forwards=100,
                   generated_ids=[2]*111, stop_reason='length', end_token_count=0, mtp_verified=0,
                   decode_seconds=5., memory_snapshot={'ledger': {'peak_bytes': 10}})
        self.assertEqual(window(row, 10)[1], 20.)
        for key, invalid in [('warmup', 0), ('input_count', 639), ('input_ids', []), ('generated_ids', [2]*110),
                             ('end_token_count', 1), ('mtp_verified', 10), ('decode_seconds', float('nan'))]:
            with self.assertRaises(ValueError, msg=key):
                window(dict(row, **{key: invalid}), 10)
        with self.assertRaises(ValueError):
            window(row, 9)

    def test_audit_requires_all_logits_and_routes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            d = Path(tmp)
            tokens = dict(input=[3], generated=[2]*8, stop_reason='length', logits_shape=[8, 248320])
            result = dict(input_complete=True, state_valid=True, tail_is_end=False,
                          memory_snapshot={'ledger': {'peak_bytes': 10}})
            (d/'tokens.json').write_text(json.dumps(tokens))
            (d/'result.json').write_text(json.dumps(result))
            layers = [dict(layer=i, actual=list(range(8)), executed=list(range(8))) for i in range(40)]
            steps = [json.dumps(dict(position=i+1, layers=layers)) for i in range(7)]
            trace = d/'routes'
            trace.write_text('\n'.join(steps))
            (d/'logits.f32').write_bytes(b'')
            with self.assertRaises(ValueError):
                audit(d, trace, 10)
            (d/'logits.f32').write_bytes(bytes(8*248320*4))
            self.assertEqual(audit(d, trace, 10)[0], tokens)
            trace.write_text('\n'.join(steps[:-1]))
            with self.assertRaises(ValueError):
                audit(d, trace, 10)
