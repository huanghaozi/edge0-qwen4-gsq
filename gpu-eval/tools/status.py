"""自动汇总，不展示原题、答案、模型输出。只有完全配对后才给出整套差值。"""
import argparse,json,random,statistics,time,os,sys,subprocess
from pathlib import Path
from collections import defaultdict
from server import RUN, ROOT
BENCH={'gpqa':('GPQA-Diamond',198,3,86.03,88.72),'aime25':('AIME25',30,10,92.33,95.33),'lcb6':('LiveCodeBench v6',175,3,68.38,70.86)}
def ci(data,seed=42):
    if len(data)<20:return '—'
    rng=random.Random(seed)
    sims=sorted(sum(rng.choices(data,k=len(data)))*100/len(data) for _ in range(3000))
    return f'[{sims[74]:+.2f}, {sims[2924]:+.2f}]'
def render(rows):
    by_id={}
    rows=list(rows)
    have_bf=any(r['mode']=='bfple' for r in rows)
    lines=['# Rapid 与 GSQ-RCO 本机配对评测','',time.strftime('更新于 %Y-%m-%d %H:%M:%S 本机时间'),'',
        '尚未完成的部分只显示进度和命中数。按各题全部采样的平均正确率计分，分差为 Rapid 减本机 GSQ，单位为百分点。','',
        '| 项目 | 每种模式目标 | Rapid 已生成 | GSQ 已生成 | 已配对判分 | 配对命中 Rapid / GSQ | 发布 IQ2_S | 发布 BF16 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        k=r['task'];mode=r['mode']
        ident=(k,r['index'],r['repeat'],mode)
        assert ident not in by_id and mode in ('rapid','gsq','bfple') and 0<=r['index']<BENCH[k][1] and 0<=r['repeat']<BENCH[k][2]
        assert r['score'] in (0,1,None)
        by_id[ident]=r
    complete=[];stats=[]
    for k,(label,n,reps,pub,base) in BENCH.items():
        pairs=[]; by_question=defaultdict(list)
        for i in range(n):
            for j in range(reps):
                r,g=(by_id.get((k,i,j,mode)) for mode in ('rapid','gsq'))
                if not r or not g or r['score']==None or g['score']==None:continue
                assert all(r[x]==g[x] for x in ['prompt_hash','seed','protocol','llama'])
                pairs.append((r['score'],g['score']))
                by_question[i].append(r['score']-g['score'])
        nr,ng=[sum(t==k and m==mode for t,i,j,m in by_id) for mode in ('rapid','gsq')]
        ar=sum(a for a,b in pairs); ag=sum(b for a,b in pairs)
        hits=f'{ar} / {ag}' if pairs else '—'
        lines.append(f'| {label} | {n} × {reps} | {nr} | {ng} | {len(pairs)} | {hits} | {pub:.2f} | {base:.2f} |')
        if len(pairs)==n*reps:
            delta=100*(ar-ag)/len(pairs)
            conf=ci([statistics.mean(x) for x in by_question.values()])
            complete.append(f'| {label} | {100*ar/len(pairs):.2f} | {100*ag/len(pairs):.2f} | {delta:+.2f} | {conf} | {100*ar/len(pairs)-pub:+.2f} |')
        for mode in ('rapid','gsq','bfple'):
            rec=[v for (t,_,_,m),v in by_id.items() if t==k and m==mode]
            if not rec:continue
            length=[x['usage']['completion_tokens'] for x in rec]
            stats.append(f"| {label} | {mode} | {len(rec)} | {sum(x['score']!=None for x in rec)} | {sum(x['finish']=='length' for x in rec)} | {sum(x.get('empty',False) for x in rec)} | {statistics.median(length):g} | {sum(length)/sum(x['seconds'] for x in rec):.1f} |")
    lines+=['','## 完成项目的正确率与差值','','| 项目 | Rapid % | 本机 GSQ % | 配对差 | 95% 区间 | 与发布 IQ2_S 差 |','|---|---:|---:|---:|---:|---:|']+complete
    if not complete:lines=lines[:-2]+['三个项目均未完成，暂不估计整体能力损失。']
    if have_bf:
        lines+=['','## 使用发布方 BF16 n-gram 表的额外对照','',
                'bfple 是 IQ2_S 主模型搭配发布方 BF16 表。gsq 使用 Q8_0 表。两者都保持完整专家数。','',
                '| 项目 | 与 bfple 比较 | 成对份数 | 配对命中 / bfple 命中 | 完整分差 | 95% 区间 |',
                '|---|---|---:|---:|---:|---:|']
        for task,(label,n,reps,_,_) in BENCH.items():
            for mode in ('rapid','gsq'):
                differences=defaultdict(list)
                a=b=count=0
                for i in range(n):
                    for j in range(reps):
                        x,y=[by_id.get((task,i,j,t)) for t in (mode,'bfple')]
                        if not x or not y or None in (x['score'],y['score']):continue
                        assert all(x[kk]==y[kk] for kk in ['prompt_hash','seed','protocol','llama'])
                        a+=x['score'];b+=y['score'];count+=1
                        differences[i].append(x['score']-y['score'])
                delta=f'{100*(a-b)/count:+.2f}' if count==n*reps else '—'
                interval=ci([statistics.mean(q) for q in differences.values()]) if count==n*reps else '—'
                lines.append(f'| {label} | {mode} | {count} | {a} / {b} | {delta} | {interval} |')
    lines+=['','## 生成情况','','| 项目 | 模式 | 生成 | 判分 | 达到上限 | 空回答 | 输出 token 中位数 | 含预填充 tok/s |','|---|---|---:|---:|---:|---:|---:|---:|']+stats
    total=4257 if have_bf else 2838
    lines+=['',f'共生成 {len(rows)} / {total} 份，已判分 {sum(r["score"]!=None for r in rows)} 份。未判分、服务异常和中断不算答错。','',
      '区间按题聚类，对同题配对分差有放回抽样 3,000 次，取 2.5% 和 97.5% 分位。不同推理后端有数值差异。仅本机同机配对差用于分析近似解码影响。','',
      '参考 [GSQ-RCO 模型卡](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) 和 [评测说明](https://github.com/IST-DASLab/GSQ-RCO-eval/tree/180f864f31fc3ca572944289404dc4054676c3f5)。']
    from duplicates import summary
    lines+=summary(rows)
    return '\n'.join(lines)+'\n'
def collect():
    for path in (RUN/'private').glob('*.json'):
        r=json.loads(path.read_text('utf8'))
        r['empty']=not bool(r['answer'].strip())
        if 'answer_stats' not in r:
            from duplicates import scan
            r['answer_stats']=scan(r['answer'])
        mark=RUN/'marks'/path.name
        if r['task']=='lcb6' and mark.exists():
            import hashlib
            item=json.loads(mark.read_text('utf8'))
            assert item['sha']==hashlib.sha256(path.read_bytes()).hexdigest()
            r['score']=item['score']
        yield {k:v for k,v in r.items() if k not in ('answer','code')}
def main():
    quiet='--quiet' in sys.argv
    if quiet and (ROOT/'tools/judge.py').exists() and any((RUN/'private').glob('*-lcb6-*.json')):
        # 每次只处理一个，容器不可用时维持待判。批量判分从单独入口运行。
        try:
            subprocess.run([sys.executable,str(ROOT/'tools/judge.py'),'--next'],cwd=ROOT,timeout=65,check=True)
        except Exception as exc:
            (RUN/'judge-status.txt').write_text(time.strftime('%F %T')+' '+type(exc).__name__+'，请检查本机 Docker Desktop 或单独执行判分脚本。','utf8')
    result=render(list(collect()))
    target=RUN/'评测进度.md'
    tmp=RUN/f'summary-{os.getpid()}.tmp'
    tmp.write_text(result,'utf8');os.replace(tmp,target)
    if not quiet:
        print(result)
        if (RUN/'status.json').exists():print((RUN/'status.json').read_text('utf8'))
if __name__=='__main__':main()
