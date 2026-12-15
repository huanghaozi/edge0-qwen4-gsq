"""使用作者指定的 LightEval 题目、打分函数和 LiveCodeBench OpenAIChat 提示。"""
from server import DATA, ROOT
import sys, csv, random, json, os, logging
from types import SimpleNamespace
sys.path.insert(0,str(ROOT/'LiveCodeBench'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
logging.disable(logging.WARNING)
if os.name=='nt':
    # Windows spawn cannot pickle the nested function in LightEval's timeout wrapper.
    # Keep the same deadlines. This wrapper changes no parser, regex or comparison.
    from queue import Queue, Empty
    from threading import Thread
    import lighteval.utils.timeout as timeouts
    def timed(seconds=10,timeout_seconds=None):
        def decorate(fn):
            def wrapper(*args,**kwargs):
                q=Queue()
                def call():
                    try:q.put((True,fn(*args,**kwargs)))
                    except BaseException as ex:q.put((False,ex))
                Thread(target=call,daemon=True).start()
                try: ok,val=q.get(timeout=timeout_seconds or seconds)
                except Empty:raise TimeoutError()
                if not ok:raise val
                return val
            return wrapper
        return decorate
    timeouts.timeout=timed
from lighteval.tasks.tasks.gpqa import gpqa_instruct_prompt
from lighteval.tasks.tasks.aime import aime_prompt
from lighteval.metrics.metrics import Metrics
from lighteval.models.model_output import ModelResponse
from lcb_runner.lm_styles import LMStyle
from contextlib import chdir
with chdir(ROOT/'LiveCodeBench'):
    import runpy
    format_prompt_generation=runpy.run_path("lcb_runner/prompts/code_generation.py")["format_prompt_generation"]
from lcb_runner.utils.extraction_utils import extract_code
import pyarrow.parquet as pq
COUNT={'gpqa':198,'aime25':30,'lcb6':175}
N={'gpqa':3,'aime25':10,'lcb6':3}
SCORERS={'gpqa':Metrics.gpqa_instruct_pass_at_k.value.sample_level_fn.compute_score,
         'aime25':Metrics.avg_at_n_math.value.sample_level_fn.compute_score}
def grade(task,doc,text):
    return int(SCORERS[task](doc,ModelResponse(text=[text or ''])))
def tasks():
    out={k:[] for k in COUNT}
    random.seed(42)
    with (DATA/'gpqa.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            doc=gpqa_instruct_prompt(row,'gpqa:diamond')
            out['gpqa'].append(([dict(role='user',content=doc.query)],doc))
    for row in pq.read_table(DATA/'aime.parquet').to_pylist():
        doc=aime_prompt(row,'aime25')
        out['aime25'].append(([dict(role='user',content=doc.query)],doc))
    with (DATA/'test6.jsonl').open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                rec=json.loads(line)
                out['lcb6'].append((format_prompt_generation(SimpleNamespace(**rec),LMStyle.OpenAIChat),rec['question_id']))
    assert {k:len(v) for k,v in out.items()}==COUNT
    return out
def check(out):
    d=out['gpqa'][0][1]
    assert sum(grade('gpqa',d,'Answer: '+c) for c in 'ABCD')==1
    assert grade('gpqa',d,'Answer: '+d.get_golds()[0])==1
    a=aime_prompt(dict(problem='2+2?',answer='4'),'aime25')
    assert grade('aime25',a,r'Therefore, the final answer is: $\boxed{4}$. I hope it is correct')==1
    assert grade('aime25',a,r'$\boxed{5}$')==0
    assert all(grade(k,doc,'')==0 for k,doc in [('gpqa',d),('aime25',a)])
    print('LightEval + LCB OK',COUNT,flush=True)
if __name__=='__main__':check(tasks())
