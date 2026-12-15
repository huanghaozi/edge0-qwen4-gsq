"""校验模板、预算和提示长度。只在本机已有评测服务时执行。"""
from server import RUN,payload
from tasks import tasks
import requests,re,json
def check():
    state=json.loads((RUN/'status.json').read_text('utf8'))
    name=state['id'].split('-')[0]
    log=(RUN/f'server-{name}.log').read_text('utf8',errors='ignore')
    url=re.findall(r'listening on (http://127\.0\.0\.1:\d+)',log)[-1]
    s=requests.Session();s.trust_env=False
    def local(path,obj):
        r=s.post(url+path,json=obj,allow_redirects=False,timeout=15)
        r.raise_for_status()
        return r.json()
    all_lens=[]
    for k,items in tasks().items():
        lens=[]
        for messages,_ in items:
            p=local('/apply-template',payload(messages,123))['prompt']
            assert 'Reasoning effort is set to xhigh.' in p
            lens.append(len(local('/tokenize',dict(content=p,add_special=True,parse_special=True))['tokens']))
        print(k,len(lens),min(lens),max(lens),'n%256==1',sum(n%256==1 for n in lens),flush=True)
        assert max(lens)+128000<135168
        assert all(n%512!=1 for n in lens)
        if k=='gpqa':assert lens[78]==412
        all_lens+=lens
    print('Safe batches',[b for b in range(128,513,16) if all(n%b!=1 for n in all_lens)])
if __name__=='__main__':check()
