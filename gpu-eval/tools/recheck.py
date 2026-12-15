"""核对已生成记录的 LightEval 重评分，仅显示聚合数，不打印题目和原始回答。"""
import json,re,hashlib
from tasks import tasks,grade,check,extract_code,LMStyle
from server import RUN
def main():
    qs=tasks();check(qs)
    stats={}
    for p in sorted((RUN/'private').glob('*.json')):
        r=json.loads(p.read_text('utf8')); k=r['task']
        msg,doc=qs[k][r['index']]
        assert hashlib.sha256(json.dumps(msg,sort_keys=True).encode()).hexdigest()==r['prompt_hash']
        if k=='lcb6':
            assert r['code']==extract_code(r['answer'],LMStyle.OpenAIChat)
        else:
            assert grade(k,doc,r['answer'])==r['score']
        counts=stats.setdefault((r['mode'],k),dict(total=0,empty=0,format_diff=0))
        counts['total']+=1
        counts['empty']+=int(not r['answer'].strip())
        if k=='gpqa':
            end=re.findall(r'(?i)\bAnswer\s*:\s*([A-D])\b',r['answer'])
            if end:counts['format_diff']+=int((end[-1].upper()==doc.get_golds()[0])!=bool(r['score']))
    print(stats)
if __name__=='__main__':main()
