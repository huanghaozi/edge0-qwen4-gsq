import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import unittest.mock

from tablet_full import ROOT, RAPID_COUNTS, checked, options, settings, weights
from fusion_ab import valid_route
from tablet_subset import FOCUS, subset
from tablet_turbo import alignment


class FullTests(unittest.TestCase):
    def test_expert_prefix(self):
        self.assertEqual(sum(RAPID_COUNTS), 108)
        self.assertEqual(len(RAPID_COUNTS), 40)
        for j, n in enumerate(RAPID_COUNTS):
            row = dict(layer=j, actual=list(range(8)), executed=list(range(n)))
            self.assertTrue(valid_route(row, j, RAPID_COUNTS))
            self.assertFalse(valid_route(row, j))
            self.assertFalse(valid_route(dict(row, executed=row['executed'][::-1]), j, RAPID_COUNTS))
            self.assertFalse(valid_route(dict(row, actual=[0]*8), j, RAPID_COUNTS))
            self.assertTrue(valid_route(dict(row, executed=row['actual']), j))
        with unittest.mock.patch.dict(os.environ, EDGE0_W4_RAPID='1', EDGE0_W4_SCREEN='1'):
            self.assertFalse(any(k.startswith('EDGE0_W4') for k in settings(ROOT, [1,1])))

    def test_full_routing(self):
        args = options(ROOT, ROOT/'bin/edge0-infer', 8, 16_000_000_000)
        self.assertIn('experts=resident', args)
        self.assertIn('routing=actual', args)
        self.assertFalse(any(x.startswith(('decode_', 'prompt_experts', 'expert_slots')) for x in args))
        self.assertEqual(weights(list(range(8)), 'auto'), [10]*6+[24]*2)
        self.assertEqual(weights([1,3], 'auto'), [1,1])
        with unittest.mock.patch.dict(os.environ, EDGE0_MTP_BATCH='1'):
            s = settings(ROOT, [1,1])
            self.assertNotIn('EDGE0_MTP_BATCH', s)
            self.assertEqual(s['EDGE0_GSQ_PLAN'], '1')
            self.assertEqual(s['EDGE0_MAP_EXPERTS'], '1')
            self.assertEqual(s['EDGE0_GSQ_PROFILE'], '0')
            self.assertEqual(settings(ROOT,[1,1],True,False)['EDGE0_GSQ_PLAN'], '0')

    def test_checked(self):
        row = dict(type='run', input_count=627, input_ids=[1]*627, generated_ids=list(range(111)),
                   warmup=10, decode_forwards=100, end_token_count=0, stop_reason='length', mtp_verified=0,
                   decode_seconds=10., memory_snapshot={'ledger': {'peak_bytes': 10}})
        self.assertEqual(checked(row, 10)[1], 10)
        for change in (dict(decode_forwards=99),dict(end_token_count=1),dict(mtp_verified=1),
                       dict(generated_ids=[2]*111),dict(generated_ids=list(range(110))+[248320])):
            with self.assertRaises(ValueError):
                checked(dict(row, **change), 10)
        self.assertEqual(alignment([8, 9], [0, 3, 9], False), (1, 1))

    def test_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data'
            lines = [json.dumps(dict(id=k, prompt='正文<<<材料结束>>>旧任务')) for k in FOCUS]
            path.write_text('\n'.join(lines), encoding='utf8')
            self.assertTrue(all(p.startswith('正文<<<材料结束>>>') and '旧任务' not in p for p in subset(path).values()))
            path.write_text(lines[0], encoding='utf8')
            with self.assertRaises(ValueError):
                subset(path)

    @unittest.skipUnless((ROOT/'bin/ple-q8').exists(), '发行包内执行转换器回归')
    def test_converter(self):
        converter = str(ROOT/'bin/ple-q8')
        x = [0.]*32+[-1.,1.,-.5,.5]*8
        buf = subprocess.check_output([converter], input=struct.pack('<64e', *x))
        self.assertEqual(len(buf), 68)
        self.assertEqual(buf[:34], bytes(34))
        scale, *q = struct.unpack('<e32b',buf[34:])
        self.assertEqual(q[:2], [-127,127])
        self.assertLess(max(abs(a*scale-b) for a,b in zip(q,x[32:])), .0041)
        for bad in (b'x',struct.pack('<32e', *([float('nan')]*32))):
            self.assertNotEqual(subprocess.run([converter],input=bad,capture_output=True).returncode,0)


if __name__ == '__main__':
    unittest.main()
