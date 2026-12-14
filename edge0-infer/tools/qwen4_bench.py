"""Run matched greedy trials. Store complete evidence, never count post-EOS output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import statistics

ROOT = Path(__file__).resolve().parents[1]
QUERY = 'Explain how a compiler optimizes matrix multiplication, with a worked example.'
REFERENCE = [760, 1156, 16561, 25, 328, 814, 20139, 1204]


def report_627(out):
    text = (ROOT / 'tests/fixtures/bench/library-report-prompt-head.txt').read_text(encoding='utf-8')
    if hashlib.sha256(text.encode()).hexdigest() != 'c012c90ed2e5a0628a95d18640709f9018700f4f1e2e68c45ab3475f7a4a61dd':
        raise ValueError('unexpected report fixture')
    # Drop just the final comma clause; preserve punctuation and the chat suffix.
    text = text.rsplit('\uff0c', 1)[0] + '\u3002\n'
    prompt = out / 'report-short.txt'
    with prompt.open('xb') as f:
        f.write(text.encode())
    return prompt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'model', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--threads', type=int, default=14)
    p.add_argument('--split', default='auto')
    p.add_argument('--tp-threads',type=int,choices=range(1,257),metavar='N')
    p.add_argument('--profile',type=Path)
    p.add_argument('--tp', choices=['off','head','dense','auto','compare'], default='off',
                   help='Compare a pinned first-node baseline, layer split and row-sharded projections')
    p.add_argument('--mtp', action='store_true')
    p.add_argument('--batch', choices=['audit','commit'])
    p.add_argument('--scan',action='store_true')
    p.add_argument('--recent-bias',type=int,default=0)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--length-627', action='store_true', help='use a shortened report, not the original fixture')
    p.add_argument('--qsa', action='store_true', help='exercise sparse selection beyond 2048 tokens')
    p.add_argument('--check-iq2', action='store_true', help='compare IQ2_S + F16 smoke to frozen MNN IDs')
    p.add_argument('--mapped', action='store_true')
    p.add_argument('--slots', type=int, choices=range(8,257), metavar='8..256')
    p.add_argument('--learned', action='store_true')
    p.add_argument('--prefetch-k', type=int, choices=range(1,9), default=2)
    p.add_argument('--budget', type=int, default=16000000000)
    p.add_argument('--runs', type=int, default=1)
    p.add_argument('--timeout', type=int, default=600)
    a = p.parse_args()
    if a.tp=='auto':
        if not a.profile: p.error('--tp auto requires --profile')
        from validation.tp_profile import options
        measured=options(a.profile,a.threads,a.tp_threads,a.model)
    if a.mapped and a.split=='auto':
        a.split='off'
    if a.tp!='off' and (a.split=='off' or sys.platform!='linux'):
        p.error('tensor parallelism requires Linux and --split FIRST:SECOND:LAYER')
    if a.batch and (a.slots or a.qsa):
        p.error('batch verification requires resident experts and <=2048 tokens')
    if a.scan and not a.slots or a.recent_bias and not a.learned:
        p.error('scan needs slots; recent bias needs learned heads')
    if (a.learned and not a.slots) or (a.mapped and a.slots):
        p.error('learned requires --slots; slots cannot use --mapped')
    if sum([a.qsa,a.smoke,a.length_627]) > 1 or (a.mtp and a.qsa) or a.check_iq2 and not a.smoke or a.mapped and a.split != 'off' or min(a.threads, a.runs, a.timeout) <= 0:
        p.error('invalid mode, thread count, runs or timeout')
    a.out.mkdir(exist_ok=True)
    prompt = ROOT / 'tests/fixtures/bench/library-report-prompt-head.txt'
    if a.length_627:
        prompt = report_627(a.out)
    if a.smoke:
        prompt = a.out / 'compiler.txt'
        with prompt.open('x', encoding='utf-8') as f:
            f.write(QUERY)
    if a.qsa:
        data = prompt.read_bytes()
        prompt = a.out / 'report-repeated.txt'
        with prompt.open('xb') as f:
            f.write(data * 4)
    warmup, count = (0, 7) if a.smoke or a.qsa else (10, 100)
    modes = [('actual', 'off', False, 'off')] if a.tp!='off' or a.split=='off' else []
    variants = ['off','head','dense'] if a.tp=='compare' else list(dict.fromkeys(['off',a.tp]))
    for tp in variants:
        if a.split != 'off':
            modes.append(('actual',a.split,False,tp))
        if a.learned:
            modes.append(('learned',a.split,False,tp))
        elif not a.slots and a.tp=='off':
            modes.append(('history',a.split,False,tp))
        if a.mtp:
            modes.append(('learned' if a.learned else 'actual',a.split,True,tp))
        if a.batch:
            modes.append(('actual',a.split,a.batch,tp))
    baseline = None
    summary = {}
    for route, split, mtp, tp in modes:
        key = route + ('-split' if split != 'off' else '') + ('-mtp' if mtp else '')
        if isinstance(mtp,str): key+='-'+mtp
        if tp!='off': key+='-'+tp
        env = os.environ.copy()
        env.pop('EDGE0_TEACHER_TRACE', None)
        for k, enabled in [('EDGE0_MAP_EXPERTS', a.mapped), ('EDGE0_MTP', mtp),
                           ('EDGE0_MTP_BATCH',isinstance(mtp,str)), ('EDGE0_MTP_COMMIT',mtp=='commit')]:
            env.pop(k, None)
            if enabled:
                env[k] = '1'
        cmd = [str(a.binary.resolve()), 'bench', '--model', str(a.model), '--device', 'cpu',
               '--user-file', str(prompt), '--warmup', str(warmup), '--ntok', str(count), '--show-ids',
               '--runs', str(a.runs), '--threads', str(a.threads), '--prefill-threads', str(a.threads),
               '--memory-budget', str(a.budget), '--temperature', '0', '--presence-penalty', '0',
               '--thinking', 'on' if a.smoke else 'off',
               '--model-option', 'routing=' + route, '--model-option', 'numa_split=' + split]
        if tp!='off':
            cmd += ['--model-option','tensor_parallel='+tp]
            if tp=='auto': cmd+=measured
            elif a.tp_threads: cmd+=['--model-option',f'tp_threads={a.tp_threads}']
        if a.tp!='off' and split=='off':
            cmd = [sys.executable,str(ROOT/'tools'/'gsq_single_node.py'),a.split]+cmd
        if sys.platform == 'linux' and Path('/usr/bin/time').exists():
            cmd = ['/usr/bin/time', '-v', '-o', str(a.out / (key + '.time'))] + cmd
        if a.qsa:
            cmd += ['--prefill-chunk', '512']
        if a.slots:
            cmd += ['--model-option', 'experts=slots', '--model-option', f'expert_slots={a.slots}', '--breakdown']
            if a.scan: cmd+=['--model-option','slot_policy=scan']
        if route == 'learned':
            cmd += ['--model-option', f'prefetch_k={a.prefetch_k}']
            cmd += ['--model-option', f'recent_bias={a.recent_bias}']
        path = a.out / (key + '.jsonl')
        with path.open('xb') as stdout, path.with_suffix('.stderr').open('xb') as stderr:
            print(key, cmd, flush=True)
            subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True, timeout=a.timeout)
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.startswith('{')]
        runs = [r for r in rows if r['type'] == 'run']
        if len(runs) != a.runs:
            raise SystemExit('incomplete run log: ' + key)
        for r in runs:
            ids = r['generated_ids']
            if len(ids) != 1 + warmup + count or r['end_token_count'] or r['decode_seconds'] <= 0:
                raise SystemExit(f'{key}: incomplete window or EOS; inspect {path}')
            if baseline is None:
                baseline = (r['input_ids'], ids)
            if baseline != (r['input_ids'], ids):
                raise SystemExit(f'{key}: input or greedy output changed; inspect {path}')
            if a.check_iq2 and (r['input_count'] != 37 or ids != REFERENCE):
                raise SystemExit(f'IQ2 reference mismatch: {ids}')
            peak = r['memory_snapshot']['ledger']['peak_bytes']
            if a.slots:
                activity = r['weight_activity']
                print('slot activity', activity['decode'], 'prefetch', activity['prefetch'])
                if route == 'learned' and not activity['prefetch']['predicted_ids']:
                    raise SystemExit('learned predictor did not run')
            if mtp and not r['mtp_verified']:
                raise SystemExit(f'MTP requested but no draft verified; inspect {path}')
            if mtp:
                print({k:v for k,v in r.items() if k.startswith('mtp_')})
            if isinstance(mtp,str) and not r['mtp_batches']:
                raise SystemExit('no two-row verification ran')
            if mtp=='audit' and (not r['mtp_compared'] or r['mtp_drift']):
                raise SystemExit(f'{key}: serial logit audit failed; inspect {path}')
            print(key, 'prompt', r['input_count'], 'decode', round(count / r['decode_seconds'], 3),
                  'ledger bytes', peak, 'first IDs', ids[:8], flush=True)
            if a.length_627 and r['input_count'] != 627:
                raise SystemExit('shortened report token count mismatch')
            if a.qsa and r['input_count'] < 2052:
                raise SystemExit('did not exceed dense attention budget')
            if not (a.smoke or a.qsa) and r['input_count'] != 627:
                print('WARNING: original text does not tokenize to 627; not a 627-token acceptance run')
            if peak > a.budget:
                raise SystemExit('ledger exceeded budget')
        speed=statistics.median(count/r['decode_seconds'] for r in runs)
        control=key.removesuffix('-'+tp) if tp!='off' else 'actual'
        ref=summary[control]['median_tok_s'] if control in summary else speed
        summary[key]=dict(median_tok_s=speed,relative_to=control,speedup=speed/ref,
                          peak_ledger_bytes=max(r['memory_snapshot']['ledger']['peak_bytes'] for r in runs),
                          input_tokens=runs[0]['input_count'],timed_tokens=count,runs=len(runs))
        print(key,'median',round(speed,3),'tok/s, ratio vs',control,round(speed/ref,3))
    with (a.out/'summary.json').open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2)


if __name__ == '__main__':
    main()
