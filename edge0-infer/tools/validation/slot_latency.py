"""Fresh-process slot latency comparisons. Never drops the OS page cache."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('--binary',type=Path,default=Path('bin/edge0-infer'))
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--readers',type=int,choices=range(1,9),nargs='+',default=[4])
    p.add_argument('--slots',type=int,nargs='+',default=[32])
    p.add_argument('--runs',type=int,default=2)
    p.add_argument('--timeout',type=int,default=600)
    p.add_argument('--tp',nargs='+',choices=['off','head','dense'],default=['off'])
    p.add_argument('--budget',type=int,default=10000000000)
    p.add_argument('--user',default='Explain how a compiler optimizes matrix multiplication, with a worked example.')
    args=p.parse_args()
    if min(args.threads,args.runs,args.budget)<1 or args.tokens<2 or not all(8<=s<=256 for s in args.slots):
        p.error('invalid workload')
    scratch=Path(os.environ.get('EDGE0_TMPDIR','/storage/tmp')).resolve(strict=True)
    out=Path(tempfile.mkdtemp(prefix='edge0-profile.',dir=scratch))
    print('Logs:',out,flush=True)
    env=dict(os.environ,TMPDIR=str(scratch),TMP=str(scratch),TEMP=str(scratch),EDGE0_QWEN4_SLOT_TRANSFERS='1')
    for key in ('EDGE0_TEACHER_TRACE','EDGE0_MTP','EDGE0_MAP_EXPERTS'):
        env.pop(key,None)
    baseline=None
    tests=[(s,r,t) for s in args.slots for r in args.readers for t in args.tp]
    for rep in range(args.runs):
        for slots,readers,tp in (reversed(tests) if rep%2 else tests):
            label=f'run{rep}-s{slots}-r{readers}-{tp}'
            env['EDGE0_NUMA_READERS_PER_NODE']=str(readers)
            cmd=[str(args.binary.resolve()),'run','--verbose','--model',str(args.model),'--device','cpu',
                 '--threads',str(args.threads),'--prefill-threads',str(args.threads),'--model-option','experts=slots',
                 '--model-option',f'expert_slots={slots}','--model-option',f'tensor_parallel={tp}',
                 '--memory-budget',str(args.budget),'--max-tokens',str(args.tokens),'--temperature','0',
                 '--presence-penalty','0','--thinking','off','--user',args.user]
            run=subprocess.run(cmd,env=env,capture_output=True,timeout=args.timeout)
            (out/(label+'.stderr')).write_bytes(run.stderr)
            (out/(label+'.txt')).write_bytes(run.stdout)
            lines=run.stderr.decode(errors='replace').splitlines()
            if run.returncode: raise SystemExit(f'{label}: {lines[-1:]}; see {out}')
            row=next(json.loads(s) for s in lines if s.startswith('{"stop_reason"'))
            if not row['state_valid'] or row['generated_count']<2: raise SystemExit(label+': no valid decode window')
            if baseline is None: baseline=run.stdout
            if baseline!=run.stdout: raise SystemExit(label+': generated text differs; inspect logs')
            print(label, 'tok/s',round(row['request_summary']['decode_tokens_per_second'],3),
                  'tokens',row['generated_count'],'peak_RSS',row['memory_snapshot']['rss']['values']['peak_bytes'],flush=True)
            for line in lines:
                if line.startswith(('GSQ_PROFILE','NUMA:')): print(line,flush=True)
                if not line.startswith('GSQ_PROFILE '): continue
                data=dict(test=label,**dict(x.split('=',1) for x in line.split()[1:]))
                stats=row['weight_activity'][data['phase']]
                data.update(logical_bytes=stats['bytes'],loads=stats['loads'],hits=stats['hits'],
                            decode_tok_s=row['request_summary']['decode_tokens_per_second'],
                            peak_rss=row['memory_snapshot']['rss']['values']['peak_bytes'])
                with (out/'summary.csv').open('a',newline='',encoding='utf8') as f:
                    writer=csv.DictWriter(f,fieldnames=list(data))
                    if not f.tell(): writer.writeheader()
                    writer.writerow(data)


if __name__=='__main__': main()
