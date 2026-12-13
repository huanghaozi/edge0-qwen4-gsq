"""Replay Edge0 bench --show-ids JSONL against a dedicated local llama-server."""
import argparse
from contextlib import nullcontext
from http.client import HTTPConnection
import json
from pathlib import Path
import sys


def replay(row, port, timeout):
    prompt, expected = row['input_ids'], row['generated_ids']
    if not prompt or not expected:
        raise ValueError('expected nonempty input and generated IDs')
    body = dict(prompt=prompt, n_predict=len(expected), temperature=0,
                cache_prompt=False, return_tokens=True)
    conn = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', '/completion', json.dumps(body), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f'llama-server HTTP {response.status}')
        reply = json.load(response)
    finally:
        conn.close()
    ids, timings = reply['tokens'], reply['timings']
    if timings['prompt_n'] != len(prompt) or len(ids) != len(expected):
        raise ValueError('mismatched input or output length')
    diff = next((i for i, (a, b) in enumerate(zip(ids, expected)) if a != b), None)
    peak = row.get('memory_snapshot', {}).get('rss', {}).get('values', {}).get('peak_bytes')
    return dict(first_difference=diff, timings=timings, edge_peak=peak, tokens=ids)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('--port', type=int, default=19943)
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--out', type=Path, help='new JSONL file (default: stdout)')
    a = p.parse_args(argv)
    if not 1 <= a.port <= 65535 or a.timeout <= 0:
        p.error('invalid port or timeout')
    count = 0
    drift = False
    with a.log.open(encoding='utf-8') as log, (a.out.open('x', encoding='utf-8') if a.out else nullcontext(sys.stdout)) as out:
        for line in log:
            row = json.loads(line)
            if row['type'] != 'run':
                continue
            result = replay(row, a.port, a.timeout)
            print(json.dumps(result), file=out, flush=True)
            count += 1
            drift |= result['first_difference'] is not None
    if not count:
        p.error('no run records')
    if drift:
        raise SystemExit('greedy output drift')


if __name__ == '__main__':
    main()
