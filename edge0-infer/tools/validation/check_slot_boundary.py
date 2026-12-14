"""Verify slot prefill and decode across a real NUMA boundary against the unsplit path."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--binary',type=Path,default=Path('bin/edge0-infer'))
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--split',default='auto')
    a=p.parse_args()
    base=[str(a.binary.resolve()),'run','--model',a.model,'--device','cpu','--threads',str(a.threads),
          '--prefill-threads',str(a.threads),'--memory-budget','10000000000','--model-option','experts=slots',
          '--model-option','expert_slots=32','--thinking','off','--temperature','0','--presence-penalty','0',
          '--max-tokens','8','--user','\u4f60\u597d','--verbose']
    env=os.environ.copy()
    for key in ('EDGE0_MAP_EXPERTS','EDGE0_MTP','EDGE0_TEACHER_TRACE'):
        env.pop(key,None)
    expected=None
    for split in ('off',a.split):
        run=subprocess.run(base+['--model-option','numa_split='+split],capture_output=True,env=env)
        log=run.stderr.decode(errors='replace')
        if run.returncode: raise SystemExit(log)
        if split!='off' and 'NUMA: selected nodes' not in log:
            raise SystemExit('No physical NUMA boundary was tested')
        row=next(json.loads(line) for line in log.splitlines() if line.startswith('{"stop_reason"'))
        if (row['input_count'],row['generated_count'],row['state_valid'],row['stop_reason'])!=(24,8,True,'length'):
            raise SystemExit(log)
        if expected is not None and expected!=run.stdout: raise SystemExit('Generated output changed at boundary')
        expected=run.stdout
        print(split,'24 inputs, 8 outputs, valid state')


if __name__=='__main__': main()
