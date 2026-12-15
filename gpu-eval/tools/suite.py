"""断点续跑。每个样本一个原子文件。同题同序同随机种子，跨模型轮换。"""
import argparse,hashlib,json,os,sys,time,random,contextlib,socket,traceback,subprocess
from server import server,payload,ROOT,RUN,DATA,MODEL,EXE
from pathlib import Path
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1),'utf8')
    os.replace(tmp,path)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    for p,s in [(DATA/'gpqa.csv','41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305'),
        (DATA/'aime.parquet','b74b507c1a4de7c9fafd2c83dfe2ef7b80579bcf0e0a754a1765db0f21c205fc'),
        (DATA/'test6.jsonl','bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5'),
        (DATA/'q8-dense.w4','e80ce2270cf69706923b91d8203daff9a3c005e9d0d58dd0b854403a5c1048b8'),
        (MODEL/'base.gguf','d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11'),
        (MODEL/'ple.gguf','537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e')]:
        if digest(p)!=s:raise ValueError(f'文件校验失败 {p}')
def schedule(count,n):
    # 全部题各跑首轮，再按轮次增加样本。每个数据集内部固定打乱，避免难度顺序偏差。
    order={k:list(range(c)) for k,c in count.items()}
    rng=random.Random(20261215)
    for v in order.values():rng.shuffle(v)
    for j in range(max(n.values())):
        for i in range(max(count.values())):
            for k,ids in order.items():
                if i<len(ids) and j<n[k]:
                    ix=ids[i]
                    seed=int.from_bytes(hashlib.sha256(f'{k}/{ix}/{j}/42'.encode()).digest()[:4],'little')&2147483647
                    yield k,ix,j,seed
def key(mode,k,i,j):return f'{mode}-{k}-{i:03d}-{j:02d}'
def generate(s,u,messages,seed,ident):
    req=payload(messages,seed)
    req.update(stream=True,stream_options={'include_usage':True})
    started=time.monotonic(); last=started; chunks=0; texts=[]; scratch=[]; reasoning=0; reason=None; usage=None; ended=False; timings={}
    def progress():
        write(RUN/'status.json',dict(id=ident,state='generating',pid=os.getpid(),time=time.time(),elapsed=round(time.monotonic()-started,1),chunks=chunks))
    progress()
    with s.post(u+'/v1/chat/completions',json=req,timeout=(15,600),stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1024):
            if not line.startswith(b'data: '):continue
            if line[6:].strip()==b'[DONE]':ended=True;break
            item=json.loads(line[6:])
            if item.get('error'):raise RuntimeError('推理服务返回错误')
            if item.get('usage'):usage=item['usage']
            if item.get('timings'):timings=item['timings']
            for choice in item.get('choices',[]):
                delta=choice.get('delta') or {}
                chunks+=1
                scratch.append(delta.get('reasoning_content') or '')
                reasoning+=len(scratch[-1])
                texts.append(delta.get('content') or '')
                reason=choice.get('finish_reason') or reason
            if time.monotonic()-last>10:progress();last=time.monotonic()
    if not ended or reason not in ('stop','length') or not usage:raise RuntimeError(f'流不完整 {ended} {reason} {chunks} {usage}')
    if reason=='length' and usage['completion_tokens']<128000:raise RuntimeError('上下文提前截断')
    import zlib
    thought=''.join(scratch).encode()
    ratio=round(len(zlib.compress(thought))/len(thought),4) if thought else None
    from duplicates import scan
    answer=''.join(texts)
    return dict(reason_stats=scan(''.join(scratch)),answer_stats=scan(answer),thought_compression=ratio,answer=answer,finish=reason,reasoning_chars=reasoning,seconds=round(time.monotonic()-started,3),usage=usage,timings=timings)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--with-upstream',action='store_true',help='同时比较 IQ2_S 配 BF16 n-gram 表')
    p.add_argument('--limit',type=int,help='每种模式在完整固定顺序中执行到第几条')
    a=p.parse_args()
    lock=socket.socket();lock.bind(('127.0.0.1',56184))
    if a.verify:verify()
    if a.with_upstream:
        from upstream import UP,SHA
        if digest(UP)!=SHA:raise RuntimeError('上游 BF16 表文件校验失败')
    from tasks import tasks,check,grade,COUNT,N,extract_code,LMStyle
    questions=tasks();check(questions)
    jobs=list(schedule(COUNT,N))
    assert len(jobs)==1419 and len(set(jobs))==1419
    root=RUN/'private';root.mkdir(exist_ok=True)
    binary=digest(EXE.with_name('llama.dll'))
    modes=['rapid','gsq']+(['bfple'] if a.with_upstream else [])
    # 首先逐题配对，之后每六次切换，首尾同模式合并。
    jobs=jobs[:a.limit]
    batches=[[jobs[i]] for i in range(min(3,len(jobs)))]+[jobs[i:i+6] for i in range(3,len(jobs),6)]
    pending=[]
    for batch,items in enumerate(batches):
        for mode in modes[::(-1 if batch%2 else 1)]:
            for k,i,j,seed in items:
                ident=key(mode,k,i,j)
                path=root/(ident+'.json')
                messages,doc=questions[k][i]
                prompt_hash=hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest()
                meta=dict(id=ident,mode=mode,task=k,index=i,repeat=j,seed=seed,prompt_hash=prompt_hash,llama=binary,protocol='xhigh-128000-v1')
                if path.exists():
                    saved=json.loads(path.read_text('utf8'))
                    if any(saved.get(a)!=v for a,v in meta.items()):raise RuntimeError('续跑校验失败 '+ident)
                    continue
                pending.append((mode,path,messages,doc,meta))
    if a.with_upstream:
        # 优先跑完每个数据集的第一对，接着补同题的 BF16 表，再按题轮换。
        first={(k,i,j) for k,i,j,_ in jobs[:3]}
        def priority(item):
            mode,_,_,_,meta=item
            if (meta['task'],meta['index'],meta['repeat']) not in first:return 2
            return int(mode=='bfple')
        pending.sort(key=priority)
    print('pending',len(pending),flush=True)
    with contextlib.ExitStack() as stack:
        active=None
        for mode,path,messages,doc,meta in pending:
            if (RUN/'STOP').exists():print('已按要求在题间暂停');return
            k=meta['task']; ident=meta['id']
            print(time.strftime('%F %T'),ident,flush=True)
            # 保留首个样本已实跑的配置。首道题长 412，尾段含 156 个 token。
            ubatch=256 if (k,meta['index'],meta['repeat'])==('gpqa',78,0) else 512
            if (mode,ubatch)!=active:
                stack.close()
                write(RUN/'status.json',dict(id=ident,state='loading',time=time.time(),pid=os.getpid()))
                s,u=stack.enter_context(server(mode,ubatch=ubatch)); active=(mode,ubatch)
            rec=generate(s,u,messages,meta['seed'],ident)
            if rec['usage']['prompt_tokens']%ubatch==1:raise RuntimeError('预填充末段只有一个 token，暂停核对')
            rec['ubatch']=ubatch
            if k=='lcb6':
                rec['code']=extract_code(rec['answer'],LMStyle.OpenAIChat)
                rec['score']=None
            else:rec['score']=grade(k,doc,rec['answer'])
            write(path,dict(**meta,**rec))
            print('done',ident,rec['usage']['completion_tokens'],rec['finish'],rec['score'],flush=True)
            if (ROOT/'tools/status.py').is_file():
                try:subprocess.run([sys.executable,str(ROOT/'tools/status.py'),'--quiet'],cwd=ROOT,timeout=90,check=True)
                except subprocess.SubprocessError:print('进度汇总异常，已保存本条记录',flush=True)
    write(RUN/'status.json',dict(state='generated',time=time.time()))
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
