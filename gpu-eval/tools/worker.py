"""只允许在独立的 Linux 判分容器内运行。"""
import os,sys,json,io,base64,zlib,pickle
if __name__!='__main__' or not os.path.exists('/.dockerenv') or os.getuid()==0:
    raise SystemExit('请使用 judge.py 启动隔离容器')
from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
from lcb_runner.evaluation.pass_k_utils import compute_metrics_from_results
import numpy as np
class TextOnly(pickle.Unpickler):
    def find_class(self,module,name):
        raise ValueError('non-text test data')
r=json.load(sys.stdin)
public=json.loads(r['public_test_cases'])
try:
    private=json.loads(r['private_test_cases'])
except json.JSONDecodeError:
    encoded=zlib.decompress(base64.b64decode(r['private_test_cases']))
    private=json.loads(TextOnly(io.BytesIO(encoded)).load())
cases=public+private
assert cases
sample={'input_output':json.dumps(dict(inputs=[t['input'] for t in cases],outputs=[t['output'] for t in cases],
        fn_name=json.loads(r['metadata']).get('func_name')))}
verdict,_=check_correctness(sample,r['code'],timeout=6,debug=False)
if not len(verdict):raise RuntimeError('判分器未返回结果')
passed=len(verdict)==len(cases) and np.all(np.asarray(verdict)>0)
print('LCB_RESULT='+str(int(passed)),flush=True)
