"""Compare greedy actual and learned routing on eval JSONL rows (domain, ids, answer start index)."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def trial(a, path, domain, mode, env):
    count = a.summary_tokens if domain == 'summary' else a.tokens
    route = 'actual' if mode == 'actual' else 'learned'
    cmd = [str(a.binary.resolve()), 'bench', '--model', str(a.pilot if mode == 'pilot' else a.model),
           '--device', 'cpu', '--tokens', str(path), '--threads', str(a.threads),
           '--prefill-threads', str(a.threads), '--memory-budget', str(a.budget),
           '--warmup', '0', '--ntok', str(count), '--runs', '1', '--show-ids',
           '--temperature', '0', '--presence-penalty', '0', '--model-option', 'experts=slots',
           '--model-option', f'expert_slots={a.slots}', '--model-option', f'routing={route}']
    if route == 'learned':
        cmd += ['--model-option', f'prefetch_k={a.prefetch_k}']
    log = path.with_name(f'{path.stem}-{mode}.jsonl')
    with log.open('xb') as out, log.with_suffix('.stderr').open('xb') as err:
        subprocess.run(cmd, stdout=out, stderr=err, env=env, timeout=a.timeout, check=True)
    with log.open(encoding='utf-8') as f:
        runs = [r for r in map(json.loads, f) if r['type'] == 'run']
    if len(runs) != 1 or not runs[0]['generated_ids']:
        raise ValueError(f'expected one nonempty run: {log.name}')
    return runs[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path, help='new directory for prompt files and runtime logs')
    for name in ('binary', 'manifest', 'model'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--pilot', type=Path, help='optional second learned model')
    p.add_argument('--domains', nargs='+', default=['agent', 'summary', 'analysis'])
    p.add_argument('--per-domain', type=int, default=2)
    p.add_argument('--slots', type=int, default=32)
    p.add_argument('--prefetch-k', type=int, default=2, choices=range(1, 9))
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--budget', type=int, default=6000000000)
    p.add_argument('--timeout', type=int, default=360)
    p.add_argument('--tokens', type=int, default=20)
    p.add_argument('--summary-tokens', type=int, default=7)
    a = p.parse_args(argv)
    if min(a.per_domain, a.threads, a.budget, a.timeout, a.tokens, a.summary_tokens) <= 0 or not 8 <= a.slots <= 256:
        p.error('invalid benchmark limits')
    held = {domain: [] for domain in a.domains}
    with a.manifest.open(encoding='utf-8') as f:
        for i, doc in enumerate(map(json.loads, f)):
            if doc['split'] != 'eval' or doc['domain'] not in held:
                continue
            rows = held[doc['domain']]
            if len(rows) >= a.per_domain:
                continue
            end = doc['answer']
            if type(end) is not int or not 0 < end <= len(doc['ids']):
                p.error(f'invalid answer boundary at row {i}')
            rows.append((i, doc['ids'][:end]))
    if not all(held.values()):
        p.error('missing eval rows for a requested domain')
    env = os.environ.copy()
    for key in ('EDGE0_MTP', 'EDGE0_MTP_BATCH', 'EDGE0_MTP_COMMIT', 'EDGE0_MAP_EXPERTS', 'EDGE0_TEACHER_TRACE'):
        env.pop(key, None)
    a.out.mkdir()
    modes = ['actual', 'pilot', 'learned'] if a.pilot else ['actual', 'learned']
    for domain, rows in held.items():
        for k, (i, tokens) in enumerate(rows):
            path = a.out / f'{i}.json'
            path.write_text(json.dumps({'input': tokens}), encoding='utf-8')
            expected = None
            for mode in modes[::-1] if k % 2 else modes:
                r = trial(a, path, domain, mode, env)
                if expected is None:
                    expected = r['generated_ids']
                if r['input_ids'] != tokens or expected != r['generated_ids']:
                    raise ValueError(f'greedy output drift: row {i}, {mode}')
                stats = r['weight_activity']['prefetch']
                print(json.dumps(dict(domain=domain, row=i, mode=mode, eos=bool(r['end_token_count']),
                                      tps=None if r['end_token_count'] else r['decode_tokens_per_second'],
                                      foreground_loads=stats['foreground']['loads'], bytes=stats['bytes'],
                                      matched_ids=stats.get('matched_ids', 0), predicted_ids=stats.get('predicted_ids', 0))), flush=True)


if __name__ == '__main__':
    main()
