"""Offline tests: python -B -m unittest discover -s tools/validation"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import bench_domain
import check_teacher
import compare_edge0_llama as llama


class Validation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / 'edge.jsonl'
        self.row = dict(type='run', input_ids=[1], generated_ids=[2, 3])
        self.log.write_text(json.dumps(self.row) + '\n{"type":"summary"}\n', encoding='utf-8')
        self.manifest = self.root / 'manifest.jsonl'

    @patch.object(llama, 'HTTPConnection')
    def test_replay(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"tokens":[2,3],"timings":{"prompt_n":1},"content":"unused"}'
        with redirect_stdout(io.StringIO()) as out:
            llama.main([str(self.log), '--port', '1234', '--timeout', '10'])
        connection.assert_called_once_with('127.0.0.1', 1234, timeout=10)
        method, endpoint, body, _ = connection.return_value.request.call_args.args
        self.assertEqual((method, endpoint), ('POST', '/completion'))
        self.assertEqual(json.loads(body), dict(prompt=[1], n_predict=2, temperature=0,
                                               cache_prompt=False, return_tokens=True))
        self.assertIsNone(json.loads(out.getvalue())['first_difference'])
        self.assertNotIn('unused', out.getvalue())

    @patch.object(llama, 'HTTPConnection')
    def test_replay_drift_and_lengths(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"tokens":[2,4],"timings":{"prompt_n":1}}'
        with redirect_stdout(io.StringIO()) as out, self.assertRaisesRegex(SystemExit, 'drift'):
            llama.main([str(self.log)])
        self.assertEqual(json.loads(out.getvalue())['first_difference'], 1)
        for n, tokens in [(2, [2, 3]), (1, [2])]:
            response.read.return_value = json.dumps(dict(tokens=tokens, timings=dict(prompt_n=n)))
            with self.assertRaisesRegex(ValueError, 'length'):
                llama.replay(self.row, 1234, 10)

    def teacher(self, vector=(2, 0), routes=(4, 3)):
        self.manifest.write_text('{"ids":[1,2]}', encoding='utf-8')
        trace = self.root / 'edge.bin'
        trace.write_bytes(struct.pack('<II4f4i', 0, 2, 1, 0, 1, 0, 3, 4, 3, 4))
        (self.root / '0.bin').write_bytes(struct.pack('<II2f2i', 0, 1, *vector, *routes) * 2)
        return [str(self.root), str(trace), '--layers', '1', '--width', '2', '--top-k', '2']

    def test_teacher_split_blocks_and_reordered_routes(self):
        with redirect_stdout(io.StringIO()) as out:
            check_teacher.main(self.teacher())
        self.assertEqual(json.loads(out.getvalue()), dict(positions=2, cosine=[1], top2=[1]))

    def test_teacher_drift(self):
        for kwargs in [dict(vector=(0, 1)), dict(vector=(0, 0)), dict(routes=(4, 5))]:
            with self.subTest(kwargs=kwargs), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                check_teacher.main(self.teacher(**kwargs))

    def test_teacher_invalid_trace(self):
        args = self.teacher()
        for data in [b'', b'abc', struct.pack('<II', 1, 1), struct.pack('<II', 0, 2)]:
            (self.root / '0.bin').write_bytes(data)
            with self.assertRaises(ValueError):
                check_teacher.main(args)
        self.manifest.write_text('{"ids":[1,9]}', encoding='utf-8')
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            check_teacher.main(args)

    def domain(self, answer=1):
        rows = [dict(split=split, domain='summary', ids=[1, 999], answer=answer)
                for split in ('train', 'eval', 'eval', 'eval')]
        self.manifest.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
        return [str(self.root / 'out'), '--manifest', str(self.manifest), '--binary', 'fixture',
                '--model', 'candidate', '--domains', 'summary']

    def run_fixture(self, cmd, stdout, env, **kwargs):
        path = Path(cmd[cmd.index('--tokens') + 1])
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'input': [1]})
        self.assertEqual(cmd[cmd.index('--ntok') + 1], '7')
        self.assertNotIn('EDGE0_MTP_BATCH', env)
        stats = dict(foreground=dict(loads=1), bytes=2)
        row = dict(self.row, weight_activity=dict(prefetch=stats), end_token_count=0, decode_tokens_per_second=10)
        stdout.write(json.dumps(row).encode())

    @patch.dict(os.environ, EDGE0_MTP_BATCH='1')
    def test_domain_pairing(self):
        with patch.object(bench_domain.subprocess, 'run', side_effect=self.run_fixture) as run, redirect_stdout(io.StringIO()) as out:
            bench_domain.main(self.domain() + ['--pilot', 'pilot'])
        rows = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual([r['row'] for r in rows], [1] * 3 + [2] * 3)
        modes = ['actual', 'pilot', 'learned']
        self.assertEqual([r['mode'] for r in rows], modes + modes[::-1])
        for call, row in zip(run.call_args_list, rows):
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index('--model') + 1], 'pilot' if row['mode'] == 'pilot' else 'candidate')
            self.assertIn('routing=actual' if row['mode'] == 'actual' else 'routing=learned', cmd)

    def test_domain_rejects_answer_leak_and_drift(self):
        with patch.object(bench_domain.subprocess, 'run') as run:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench_domain.main(self.domain(-1))
            run.assert_not_called()

            def drift(*args, **kwargs):
                self.run_fixture(*args, **kwargs)
                self.row['generated_ids'] = [8, 9]

            run.side_effect = drift
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'drift'):
                bench_domain.main(self.domain())


if __name__ == '__main__':
    unittest.main()
