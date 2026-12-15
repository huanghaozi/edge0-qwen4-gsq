"""本机单槽服务。显卡只在解码时使用 Rapid，服务退出后释放显存。"""
from pathlib import Path
import contextlib, os, subprocess, socket, time, requests, json
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs'
DATA=ROOT/'data'
MODEL=Path(os.getenv('GSQ_MODEL','E:/e0-q4gsq-q8' if Path('E:/e0-q4gsq-q8/base.gguf').is_file() else str(DATA/'model'))).resolve()
EXE=ROOT/'vkbuild/bin/llama-server.exe'
RUN.mkdir(exist_ok=True)
@contextlib.contextmanager
def server(mode,ctx=135168,layers=99,log='server',ubatch=512):
    assert mode in ('rapid','gsq','bfple')
    ple=DATA/'upstream/ngram/Qwen4-35B-A3B-ngram-BF16.gguf' if mode=='bfple' else MODEL/'ple.gguf'
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    addr=f'http://127.0.0.1:{port}'
    cmd=[str(EXE),'-m',str(MODEL/'base.gguf'),'--ple',str(ple),'-dev','Vulkan0',
        '-ngl',str(layers),'-c',str(ctx),'-np','1','-b','512','-ub',str(ubatch),'-t','10','--fit','off',
        '--host','127.0.0.1','--port',str(port),'--no-mmproj','--no-warmup','--jinja','--reasoning','on',
        '--reasoning-effort','xhigh','--no-context-shift','--ctx-checkpoints','0','--cache-ram','0',
        '--temp','1','--top-p','1','--top-k','0','--min-p','0','--alias','local','-fa','on','-lv','4']
    env=os.environ.copy()
    env.pop('EDGE0_RAPID_W4',None)
    if mode=='rapid':env['EDGE0_RAPID_W4']='data/q8-dense.w4'
    session=requests.Session();session.trust_env=False
    logfile=RUN/(log+'-'+mode+'.log')
    with logfile.open('wb') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            for _ in range(480):
                if proc.poll()!=None:raise RuntimeError(f'加载失败 {logfile} ({proc.returncode})')
                try:
                    if session.get(addr+'/health',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise TimeoutError('加载超时')
            if ('Edge0 Rapid: loaded W4=435 Q8 routers=40' in logfile.read_text('utf8',errors='replace'))!=(mode=='rapid'):
                raise RuntimeError('Rapid 模式与日志不符')
            probe=session.post(addr+'/apply-template',json=payload([{'role':'user','content':'2+2?'}],123,64),timeout=15)
            probe.raise_for_status()
            if 'Reasoning effort is set to xhigh.' not in probe.json()['prompt']:raise RuntimeError('未应用 xhigh')
            print('ready',mode,ctx,layers,flush=True)
            yield session,addr
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=12)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            session.close()
def payload(messages,seed,limit=128000):
    return dict(model='local',messages=messages,temperature=1.,top_p=1.,min_p=0.,top_k=0,repeat_penalty=1.,
        frequency_penalty=0.,presence_penalty=0.,reasoning_effort='xhigh',chat_template_kwargs={'reasoning_effort':'xhigh'},
        seed=seed,max_tokens=limit,cache_prompt=False)
if __name__=='__main__':
    import sys
    with server(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'probe'+sys.argv[2]) as (s,u):
        x=s.post(u+'/v1/chat/completions',json=payload([{'role':'user','content':'Compute the sum of the squares of the first 91 positive integers. Explain your answer.'}],178,256),timeout=480)
        x.raise_for_status()
        j=x.json()
        print(j['usage'],j.get('timings'),len(j['choices'][0]['message'].get('reasoning_content') or ''))
