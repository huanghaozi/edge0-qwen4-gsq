"""Select decode projections from local edge0-matrix-bench CSVs, not hardware guesses."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics


PROJECTION = re.compile(r'(?:output|output_hc_(?:up|down)|blk\.(?:[0-9]|[123][0-9])\.'
                        r'(?:attn_(?:qkv_gate|q|k|v|output)|ssm_out|hc_(?:attn|ffn)_(?:down_inject|up)))\.weight')


def choose(files, threads, tp_threads, threshold=1.15, saving=10.0):
    if not (1 <= tp_threads <= 256 and threads >= 2 and math.isfinite(threshold) and
            threshold >= 1 and math.isfinite(saving) and saving >= 0):
        raise ValueError('invalid thread counts or thresholds')
    samples = {}
    layout = {}
    nodes = None
    for path in files:
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                name = row['tensor']
                if not PROJECTION.fullmatch(name):
                    continue
                n = int(row['threads_per_node'])
                if n != threads:
                    continue
                if n == tp_threads:
                    field = 'both_us'
                elif n == 2 * tp_threads:
                    field = 'equal_threads_us'
                else:
                    raise ValueError('CSV must measure --threads N with TP workers N or N/2 per node')
                pair = [int(row['node_a']), int(row['node_b'])]
                if pair[0] == pair[1] or min(pair)<0 or nodes is not None and nodes != pair:
                    raise ValueError('inconsistent NUMA placement')
                nodes = pair
                shape = [row['type'], int(row['cols']), int(row['rows']), int(row['matrix_bytes'])]
                if layout.setdefault(name, shape) != shape or min(shape[1:]) <= 0 or shape[2]%2:
                    raise ValueError('invalid/inconsistent tensor: '+name)
                if float(row['ref_max_abs']) != 0 or float(row['ab_max_abs']) != 0:
                    raise ValueError('numerical mismatch: '+name)
                a, b = float(row['one_us']), float(row[field])
                if not all(math.isfinite(x) and x>0 for x in (a,b)) or int(row['iters'])<1:
                    raise ValueError('invalid timing: '+name)
                samples.setdefault(name, []).append((a,b))
    if not samples:
        raise ValueError('no compatible dense measurements for this thread count')
    selected = []
    timings = {}
    for name, rows in sorted(samples.items()):
        a,b = (statistics.median(group) for group in zip(*rows))
        if a/b >= threshold and a-b >= saving and a>b:
            selected.append(name)
        timings[name] = dict(local_us=a, tp_us=b, ratio=a/b, samples=len(rows), shape=layout[name])
    return dict(version=1, threads=threads, tp_threads=tp_threads, nodes=nodes, selected=selected,
                min_speedup=threshold,min_saving_us=saving,measurements=timings)


def options(path, threads, tp_threads=None, model=None):
    profile = json.loads(Path(path).read_text(encoding='utf8'))
    if profile['version']!=1 or profile['threads']!=threads or tp_threads not in (None,profile['tp_threads']):
        raise ValueError('TP profile thread count or version mismatch')
    names = profile['selected']
    if not names or len(names)>263 or len(set(names))!=len(names) or not all(PROJECTION.fullmatch(s) for s in names):
        raise ValueError('no valid TP selection; use off when no projection wins')
    if model:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'assets'))
        from format_gguf import Reader
        tensors=Reader(Path(model)/'base.gguf').tensors
        types={0:'f32',1:'f16',8:'q8_0',12:'q4_K',13:'q5_K',14:'q6_K',23:'iq4_xs',30:'bf16'}
        for name in names:
            t=tensors[name]
            if [types.get(t.type),*t.shape,t.size]!=profile['measurements'][name]['shape']:
                raise ValueError('profile does not match model: '+name)
    return ['--model-option','tp_threads='+str(profile['tp_threads']), '--model-option','tp_select='+','.join(names)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path,nargs='+')
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--tp-threads',type=int,default=8)
    p.add_argument('--min-speedup',type=float,default=1.15)
    p.add_argument('--min-saving-us',type=float,default=10)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    plan=choose(a.csv,a.threads,a.tp_threads,a.min_speedup,a.min_saving_us)
    with a.out.open('x',encoding='utf8') as f: json.dump(plan,f,indent=2)
    rows=plan['measurements']
    local=sum(m['local_us'] for m in rows.values())
    picked=sum(m['tp_us'] if name in plan['selected'] else m['local_us'] for name,m in rows.items())
    print('selected',len(plan['selected']),'of',len(rows),'isolated sum us',round(local,2),'->',round(picked,2))
    print('Not a generation speed prediction. Validate on the same machine with --tp off auto.')


def launch(argv):
    parser=argparse.ArgumentParser(allow_abbrev=False,add_help=False)
    parser.add_argument('--model',required=True)
    parser.add_argument('--threads',type=int,required=True)
    params,_=parser.parse_known_args(argv[2:])
    extra=options(os.environ['EDGE0_TP_PROFILE'],params.threads,model=params.model)
    os.execv(argv[0],argv+['--model-option','tensor_parallel=auto']+extra)


if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['--exec']: launch(sys.argv[2:])
    else: main()
