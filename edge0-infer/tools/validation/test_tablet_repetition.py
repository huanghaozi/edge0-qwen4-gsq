import json
from pathlib import Path
import tempfile
import unittest
from repetition import analyze_run, loops, metrics, normalize, prompt, review, reviewed, windows


class RepetitionTests(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(normalize(' 质量，ＡbＣ１２３。'), '质量abc123')
        self.assertEqual(windows('abcabcabc',3), (4,7))
        self.assertEqual(windows((1,2,1,2),2), (1,3))
        self.assertIsNone(metrics('短回答')['rep12'])
        self.assertRaises(ValueError,metrics,'   。')

    def test_loops(self):
        self.assertEqual(loops('甲'*23), (0,0,0))
        self.assertEqual(loops('甲'*30), (29,30,1))
        self.assertEqual(loops('前'+'abcdefgh'*3+'尾'), (16,24,8))
        self.assertEqual(loops('abc'*9+'d'+'XY'*12), (46,27,3))
        self.assertEqual(loops('abcdefghijklmno'*2), (0,0,0))
        self.assertEqual(metrics('请，先核对。'*10)['loop_chars'],36)
        phrase = '请先核对相关资料并提供原始证明'
        s = metrics(phrase+'。甲乙丙丁。'+phrase+'。')
        self.assertEqual(s['duplicate_sentences'],1)
        self.assertGreater(s['rep12'],0)
        self.assertEqual(s['loop_hit'],0)

    def test_long(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for key in ('A001','B001'):
                (root/key).write_text(key+'正文<<<材料结束>>>旧任务',encoding='utf8')
            self.assertNotIn('旧任务',prompt(root,['A001','B001']))
            lines=['GSQ_PROFILE phase=prefill wall_s=3 storage_read_bytes=42',
                   'GSQ_PROFILE phase=decode wall_s=1 steps=5',
                   json.dumps(dict(input_complete=True,state_valid=True,reused_tokens=0,
                                   budget_peak=5,stop_reason='end_of_generation',generated_count=5,
                                   vocabulary=10,input_count=300,tail_is_end=True)),
                   'GSQ_GENERATED [1,1,1,1,1,9]']
            result=analyze_run(root/'A001',lines,5)
            self.assertEqual(result['prefill_tok_s'],100)
            self.assertEqual(result['generated'],5)
            self.assertEqual(result['token_rep4'],.5)
            self.assertRaises(ValueError,analyze_run,root/'A001',lines,4)
            lines[-1]='GSQ_GENERATED [1]'
            self.assertRaises(ValueError,analyze_run,root/'A001',lines,5)

    def test_rephrasing(self):
        text = ('## 甲\n**依据：**结合温度波动，判定设备偏差。\n'
                '## 乙\n**依据：**结合进料检查，判定材料失效。\n'
                '**依据：**检验数据缺失，需补测。')
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'review.csv'
            self.assertEqual(review(text,out),dict(body_sentences=3,review_candidates=1))
            self.assertIn('结合…判定',out.read_text(encoding='utf-8-sig'))
            self.assertRaises(ValueError,reviewed,out)
            out.write_text('序号,人工结论\n1,非复读\n2,非复读\n3,复读\n4,截断\n',encoding='utf8')
            self.assertEqual(reviewed(out)['复读率'],1/3)


if __name__=='__main__':
    unittest.main()
