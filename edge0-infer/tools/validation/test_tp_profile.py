import csv
import json
from pathlib import Path
import tempfile
import unittest

from tp_profile import choose, options


class MatrixPlan(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'dense.csv'
        self.row=dict(tensor='output.weight',type='q5_K',cols=2048,rows=248320,matrix_bytes=349634560,
                      node_a=0,node_b=1,threads_per_node=16,iters=50,one_us=6970.30496,both_us=4152.46768,
                      equal_threads_us=3664.60962,ref_max_abs=0,ab_max_abs=0)

    def table(self,*changes):
        with self.path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(self.row))
            w.writeheader()
            for change in changes: w.writerow(dict(self.row,**change))
        return [self.path]

    def test_choices(self):
        files=self.table({},dict(tensor='blk.0.hc_attn_up.weight',one_us=8,equal_threads_us=3),
                         dict(tensor='blk.0.attn_qkv_gate.weight',equal_threads_us=7100),
                         dict(tensor='blk.0.ffn_gate_exps.weight'))
        plan=choose(files,16,8)
        self.assertEqual(plan['selected'],['output.weight'])
        self.assertAlmostEqual(plan['measurements']['output.weight']['ratio'],1.902059341)
        self.assertAlmostEqual(choose(files,16,16)['measurements']['output.weight']['ratio'],1.678593429)
        path=self.path.with_suffix('.json')
        path.write_text(json.dumps(plan))
        self.assertEqual(options(path,16)[-1],'tp_select=output.weight')
        with self.assertRaises(ValueError): options(path,8)

    def test_invalid(self):
        for change in (dict(one_us='nan'),dict(node_a=1),dict(ref_max_abs=0.1),dict(ab_max_abs=1),dict(threads_per_node=4)):
            with self.assertRaises(ValueError): choose(self.table(change),16,8)

    def test_median(self):
        self.assertFalse(choose(self.table({},dict(equal_threads_us=7300),dict(equal_threads_us=7800)),16,8)['selected'])
