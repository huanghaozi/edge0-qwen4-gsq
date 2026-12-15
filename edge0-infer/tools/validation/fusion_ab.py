"""Compare exact Qwen4 decode fusion with the original graph, offline."""
import argparse
from array import array
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_bench import report_627


def valid_route(layer, j, counts=None):
    ids = layer['actual']
    count = 8 if counts is None else counts[j]
    return (layer['layer'] == j and len(ids) == 8 and len(set(ids)) == 8
            and all(type(i) is int and 0 <= i < 256 for i in ids)
            and layer['executed'] == ids[:count])


def audit(directory, routes, budget, counts=None):
    tokens = json.loads((directory / 'tokens.json').read_bytes())
    status = json.loads((directory / 'result.json').read_bytes())
    logits = (directory / 'logits.f32').read_bytes()
    trace = [json.loads(s) for s in routes.read_bytes().splitlines()]
    if (not status['state_valid'] or not status['input_complete'] or status['tail_is_end']
            or not tokens['input'] or tokens['stop_reason'] != 'length' or len(tokens['generated']) != 8
            or tokens['logits_shape'] != [8, 248320] or len(logits) != 8 * 248320 * 4
            or not all(map(math.isfinite, array('f', logits)))
            or not 0 < status['memory_snapshot']['ledger']['peak_bytes'] <= budget):
        raise ValueError(f'invalid audit result in {directory}')
    if len(trace) != 7 or any(
            step['position'] != len(tokens['input']) + i or len(step['layers']) != 40
            or any(not valid_route(layer, j, counts)
                   for j, layer in enumerate(step['layers'])) for i, step in enumerate(trace)):
        raise ValueError(f'incomplete route trace in {routes}')
    return tokens, hashlib.sha256(logits).hexdigest(), trace


def window(row, budget):
    if (row['type'] != 'run' or row['input_count'] != 627 or len(row['input_ids']) != 627
            or row['warmup'] != 10 or row['decode_forwards'] != 100 or len(row['generated_ids']) != 111
            or row['end_token_count'] or row['stop_reason'] != 'length' or row['mtp_verified']
            or not math.isfinite(row['decode_seconds']) or row['decode_seconds'] <= 0
            or not 0 < row['memory_snapshot']['ledger']['peak_bytes'] <= budget):
        raise ValueError('invalid 627+10+100 benchmark window')
    return (row['input_ids'], row['generated_ids']), 100 / row['decode_seconds']


def profile_rows(out, mode, lines):
    """Keep diagnostics separate from the uninstrumented benchmark."""
    fused = 0
    for tag, filename in [('GSQ_PROFILE ', 'phases.csv'), ('gsq-profile ', 'ops.csv')]:
        rows = [dict(test=mode, **dict(field.split('=', 1) for field in line.split()[1:]))
                for line in lines if line.startswith(tag)]
        if not rows:
            continue
        with (out / filename).open('a', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if not f.tell():
                writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            if row.get('op') == 'QWEN4_FUSION':
                fused += int(row['calls'])
            if tag == 'GSQ_PROFILE ' and row['phase'] == 'decode' and int(row['steps']):
                parts = {k: round(1000 * float(row[k]) / int(row['steps']), 2)
                         for k in ('inputs_ple_s', 'expert_load_s', 'graph_execute_s', 'other_forward_s')}
                print(mode, 'audit ms/step', {k[:-2]: v for k, v in parts.items()}, flush=True)
    return fused


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('--binary', type=Path, default=Path('bin/edge0-infer'))
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--split', default='auto', help='auto requires two nodes, off for local regression')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--slots', type=int, default=64)
    group.add_argument('--resident', action='store_true')
    p.add_argument('--budget', type=int, default=16000000000)
    p.add_argument('--tp', choices=['off', 'head', 'experts', 'auto'], default='off')
    p.add_argument('--tp-threads', type=int, default=8)
    p.add_argument('--profile', type=Path)
    p.add_argument('--length-627', action='store_true', help='also time independent processes in alternating order')
    p.add_argument('--runs', type=int, default=3, help='timed repetitions per mode')
    p.add_argument('--timeout', type=int, default=1200, help='seconds per process')
    p.add_argument('--out', type=Path, help='new, private output directory')
    a = p.parse_args()
    if not (1 <= a.threads <= 256 and 1 <= a.tp_threads <= 256 and 8 <= a.slots <= 256
            and 0 < a.budget <= 16000000000 and min(a.runs, a.timeout) > 0):
        p.error('invalid threads, slots, budget, runs or timeout')
    if (a.tp == 'auto') != bool(a.profile) or (a.tp != 'off' and a.split == 'off'):
        p.error('auto TP needs --profile, all TP modes need two NUMA nodes')
    if a.tp == 'experts' and a.resident:
        p.error('experts TP needs slots')
    common = ['--device', 'cpu', '--model', str(a.model), '--threads', str(a.threads),
              '--prefill-threads', str(a.threads), '--memory-budget', str(a.budget),
              '--temperature', '0', '--presence-penalty', '0', '--thinking', 'off',
              '--model-option', 'routing=actual', '--model-option', 'numa_split=' + a.split,
              '--model-option', 'tensor_parallel=' + a.tp]
    if a.tp == 'auto':
        from tp_profile import options
        common += options(a.profile, a.threads, a.tp_threads, a.model)
    elif a.tp in ('head', 'experts'):
        common += ['--model-option', f'tp_threads={a.tp_threads}']
    if not a.resident:
        common += ['--model-option', 'experts=slots', '--model-option', f'expert_slots={a.slots}']
    scratch = Path(os.environ.get('EDGE0_TMPDIR', '/storage/tmp')).resolve(strict=True)
    out = a.out or Path(tempfile.mkdtemp(prefix='edge0-fusion.', dir=scratch))
    if a.out:
        out.mkdir(mode=0o700)
    print('Results:', out, flush=True)
    env = dict(os.environ, EDGE0_QWEN4_SLOT_TRANSFERS='1', TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    for key in ('EDGE0_MTP', 'EDGE0_MTP_BATCH', 'EDGE0_MTP_COMMIT', 'EDGE0_MAP_EXPERTS', 'EDGE0_TEACHER_TRACE'):
        env.pop(key, None)
    (out / 'settings.json').write_text(json.dumps(dict(args=common, runs=a.runs,
        poll=env.get('EDGE0_GGML_POLL'), readers=env.get('EDGE0_NUMA_READERS_PER_NODE'))), encoding='utf8')

    def launch(label, mode, command, args):
        profile = command == 'run' and sys.platform == 'linux'
        print('Starting', label, command, flush=True)
        log = out / (label + '.stderr')
        stdout = out / (label + '.stdout')
        with stdout.open('xb') as dest, log.open('xb') as err:
            process = subprocess.run([str(a.binary.resolve()), command] + common + args,
                env=dict(env, EDGE0_QWEN4_FUSION=mode, EDGE0_GSQ_PROFILE='1' if profile else '0'),
                stdout=dest, stderr=err, timeout=a.timeout)
        lines = log.read_text(encoding='utf8', errors='replace').splitlines()
        if process.returncode:
            raise SystemExit(f'{label} failed ({process.returncode}), inspect {log}')
        if a.split != 'off' and not any('NUMA: selected nodes' in s and 'strict)' in s for s in lines):
            raise SystemExit(f'{label} did not use a strict NUMA split, inspect {log}')
        if command == 'run':
            # Per position: 81 HC mixes, 80 residuals, 40 gates and 40 expert sums.
            fused = profile_rows(out, mode, lines)
            if profile and fused != (7 * 241 if mode == 'exact' else 0):
                raise SystemExit(f'{label} unexpected fusion count {fused}, check binary and {log}')
            if profile and a.tp == 'experts':
                pairs = [dict(x.split('=', 1) for x in s.split()[1:]) for s in lines
                         if s.startswith('gsq-profile phase=decode op=EXPERT_PAIR ')]
                if sum(int(r['calls']) for r in pairs) != 7*40:
                    raise SystemExit(f'{label} unexpected paired expert count, check {log}')
        return stdout

    modes = ['off', 'exact']
    short = out / 'prompt.txt'
    short.write_text('你好，请用中文介绍一下你自己。', encoding='utf8')
    checks = []
    for mode in modes:
        dest, routes = out / mode, out / (mode + '.routes')
        launch(mode, mode, 'run', ['--user-file', str(short), '--max-tokens', '8', '--verbose',
                                    '--out', str(dest), '--route-trace', str(routes)])
        checks.append(audit(dest, routes, a.budget))
    if checks[0] != checks[1]:
        raise SystemExit('Audit failed, input/output IDs, logits or routes differ')
    print('Audit passed, 8 outputs, 7 decode steps, full logits SHA256', checks[0][1], flush=True)
    if not a.length_627:
        return
    prompt = report_627(out)
    speeds = {key: [] for key in modes}
    peak = 0
    baseline = None
    for rep in range(a.runs):
        for mode in (reversed(modes) if rep % 2 else modes):
            label = f'{rep+1}-{mode}'
            path = launch(label, mode, 'bench', ['--user-file', str(prompt), '--show-ids',
                                                 '--warmup', '10', '--ntok', '100', '--runs', '1'])
            rows = [json.loads(s) for s in path.read_bytes().splitlines() if s.startswith(b'{')]
            row, = [r for r in rows if r['type'] == 'run']
            ids, rate = window(row, a.budget)
            if baseline is not None and ids != baseline:
                raise SystemExit(f'{label} input or output IDs changed, inspect {path}')
            baseline = ids
            peak = max(peak, row['memory_snapshot']['ledger']['peak_bytes'])
            speeds[mode].append(rate)
            print(label, round(rate, 3), 'tok/s', flush=True)
    median = {mode: statistics.median(values) for mode, values in speeds.items()}
    result = dict(tok_s=speeds, median_tok_s=median, speedup=median['exact']/median['off'],
                  peak_ledger_bytes=peak, exact_ms_per_token=1000/median['exact'], input_count=627, output_count=111)
    (out / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
