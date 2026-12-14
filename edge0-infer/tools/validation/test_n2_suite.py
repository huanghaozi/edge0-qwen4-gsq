"""Exercise the packaged Bash entry and Python drivers with tiny offline fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

import n2_suite as n2


STUB = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

a = sys.argv
def val(k):
    return a[a.index(k)+1]

name = Path(a[0]).name
if name == 'perf':
    if os.getenv('DENY_PERF'):
        sys.exit(1)
    if a[1] == 'report':
        print('# confidential command line')
        print('   9.27%  edge0-infer  [.] ggml_vec_dot')
        sys.exit()
    if 'cycles:u' in val('-e'):
        sys.exit(1)
    Path(val('-o')).write_text('100,,task-clock:u\n')
    c = a[a.index('--')+1:]
    os.execv(c[0], c)
if name == 'edge0-matrix-bench':
    if '--all-dense' in a and os.getenv('FAIL_DENSE'):
        sys.exit(23)
    names = [a[i+1] for i,k in enumerate(a) if k == '--tensor'] or ['output.weight']
    print('tensor,type,cols,rows,matrix_bytes,node_a,node_b,threads_per_node,iters,one_us,both_us,equal_threads_us,ref_max_abs,ab_max_abs')
    for tensor in names:
        print(f"{tensor},q5_K,2048,248320,349634560,0,1,{val('--threads')},{val('--iters')},200,160,210,0,0")
    sys.exit()
if name != 'edge0-infer' or a[1]=='info':
    sys.exit()
assert not os.environ.get('EDGE0_MTP') and not os.environ.get('EDGE0_TP_PROFILE')
assert Path(val('--model')).name == 'my model'
if not os.getenv('SINGLE_NODE'):
    print('NUMA: selected nodes 0,1 (split layer 20, strict)', file=sys.stderr)
if os.getenv('EDGE0_NUMA_PIN') == '1':
    for i in range(2):
        print(f'NUMA: pinned graph pool node {i}', file=sys.stderr)
if 'tp_threads=8' in a:
    print('NUMA: TP worker pools node 0=8, node 1=8', file=sys.stderr)
mem = dict(ledger=dict(peak_bytes=100), rss=dict(values=dict(peak_bytes=100)))
if a[1] == 'bench':
    assert os.environ['EDGE0_GSQ_PROFILE']=='0' and val('--warmup')=='10' and val('--ntok')=='100'
    print(json.dumps(dict(type='run', input_count=627, input_ids=[1]*627, warmup=10,
          decode_forwards=100, generated_ids=[3]*111, end_token_count=0, stop_reason='length',
          mtp_verified=0, decode_seconds=10.0, memory_snapshot=mem)))
    sys.exit()
assert val('--user') in ('你好，请用中文介绍一下你自己。','你好，请用中文介绍一下你自己.') if '--user' in a else '--user-file' in a
row = dict(stop_reason='length', generated_count=int(val('--max-tokens')), input_complete=True,
           state_valid=True, tail_is_end=False, request_summary=dict(decode_tokens_per_second=8.0, decode_seconds=0.875),
           memory_snapshot=mem, weight_activity=dict(decode=dict(bytes=32, loads=1, hits=2)))
print('GSQ_PROFILE phase=decode steps=7 inputs_ple_s=0.1 expert_load_s=0.2 graph_execute_s=0.3 other_forward_s=0.4', file=sys.stderr)
print(json.dumps(row, separators=(',', ':')), file=sys.stderr)
print('private response')
if os.getenv('EDGE0_GSQ_PROFILE') in ('1','2'):
    op = 'QWEN4_FUSION' if os.getenv('EDGE0_QWEN4_FUSION') == 'exact' else 'ADD'
    print(f'gsq-profile phase=decode op={op} calls=1687 wall_ms=3.1', file=sys.stderr)
    if 'tensor_parallel=experts' in a and not os.getenv('OMIT_PAIRS'):
        print('gsq-profile phase=decode op=EXPERT_PAIR calls=280 wall_ms=2.1', file=sys.stderr)
if '--out' in a:
    d = Path(val('--out'))
    d.mkdir()
    (d/'result.json').write_text(json.dumps(row))
    (d/'tokens.json').write_text(json.dumps(dict(input=[3], generated=[1]*8, stop_reason='length', logits_shape=[8,248320])))
    with (d/'logits.f32').open('wb') as f:
        f.truncate(8*248320*4)
    layers = [dict(layer=i,actual=list(range(8)),executed=list(range(8))) for i in range(40)]
    Path(val('--route-trace')).write_text('\n'.join(json.dumps(dict(position=i,layers=layers)) for i in range(1,8)))
'''


class Options(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(n2.parse(['cases']).stages, list(n2.CASES))
        self.assertEqual(n2.parse(['tp', 'dense', 'tp']).stages, ['dense', 'tp'])
        self.assertEqual(n2.parse(['--no-perf']).stages, [s for s in n2.STAGES if s != 'perf'])


@unittest.skipUnless(sys.platform == 'linux', 'requires Bash and Linux executables')
class OfflineSuite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root/'my model'
        self.model.mkdir()
        for name in ('base.gguf', 'ple.gguf', 'assets.tsv'):
            (self.model/name).touch()
        for name in ['edge0-infer', 'edge0-matrix-bench', 'policy-check', 'dot-check', 'fusion-check', 'perf']:
            exe = self.root/name
            exe.write_text(STUB, encoding='utf8')
            exe.chmod(0o755)
        self.env = dict(os.environ, EDGE0_BIN_DIR=str(self.root), EDGE0_TMPDIR=str(self.root),
                        EDGE0_TP_PROFILE='wrong', EDGE0_MTP='1', PATH=str(self.root)+':'+os.environ['PATH'])

    def launch(self, *args, code=0, **extra):
        result = subprocess.run(['bash', n2.ROOT/'n2.sh', '--model', self.model, *args],
                                cwd=self.root, env=dict(self.env, **extra), text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        self.assertEqual(result.returncode, code, result.stdout)
        return Path(next(s.split(' ',1)[1] for s in result.stdout.splitlines() if s.startswith('本轮目录 ')))

    def test_full_suite(self):
        d = self.launch('--dual')
        log = (d/'commands.log').read_text()
        self.assertIn('--expert 3 --threads 16 --warmup 10 --iters 50', log)
        self.assertIn('--all-dense --threads 16 --warmup 5 --iters 30', log)
        self.assertIn('tensor_parallel=dense', log)
        self.assertIn('--max-tokens 32', log)
        self.assertIn('--tp off head', log)
        self.assertNotIn('--tp off head auto', log)
        self.assertEqual(len(n2.read_csv(d/'key-matrices.csv')), 9)
        self.assertEqual((d/'edge0-thread-scale.log').read_text().count('THREADS='), 8)
        self.assertEqual(len(n2.read_csv(d/'readers/summary.csv')), 6)
        self.assertEqual(len(json.loads((d/'fusion/summary.json').read_bytes())['tok_s']['exact']), 3)
        self.assertIn('cpu-clock:u', (d/'report.md').read_text())
        self.assertIn('experts8 一致', (d/'report.md').read_text())
        self.assertIn('tensor_parallel=experts', log)
        with tarfile.open(d/'results.tar.gz') as tar:
            files = tar.getnames()
            for name in ('fusion/summary.json', 'dense.csv', 'ops-8/ops.csv', 'ops-16/ops.csv',
                         'report.md', 'tp-16-8.json', 'abc/summary.csv', 'perf-stat-off.csv', 'perf-hot-exact.txt',
                         'parallel/ops.csv', 'parallel/phases.csv'):
                self.assertIn(name, files)
            for item in tar.getmembers():
                self.assertFalse(item.name.endswith(('.data', '.stderr', '.log', '.routes', '.f32')))
                self.assertEqual(item.uname, '')
                data = tar.extractfile(item).read()
                for private in (b'private response', b'confidential command line', str(self.model).encode()):
                    self.assertNotIn(private, data)

    def test_no_perf_no_overwrite_and_failure(self):
        d = self.launch('perf', 'run', DENY_PERF='1')
        self.assertIn('跳过 perf record', (d/'report.md').read_text())
        d2 = self.launch('tp', 'run', FAIL_DENSE='1', code=1)
        self.assertNotEqual(d, d2)
        self.assertTrue((d/'edge0-dense-8.log').exists() and (d2/'edge0-dense-8.log').exists())
        self.assertFalse((d2/'tp-16-8.json').exists())
        self.assertIn('23', (d2/'errors.log').read_text())
        self.launch('ops', SINGLE_NODE='1', code=1)
        invalid = self.launch('parallel', 'fusion', '--dual', OMIT_PAIRS='1', code=1)
        self.assertFalse((invalid/'fusion/summary.json').exists())


if __name__ == '__main__':
    unittest.main()
