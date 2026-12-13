"""Compare teacher manifest.jsonl + 0.bin with an Edge0 trace and sibling .jsonl (requires NumPy)."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def read_trace(path, positions, layers, width, top_k):
    # Each little-endian (layer, count) header precedes all vectors, then all routes.
    x = np.empty((layers, positions, width), dtype='<f4')
    routes = np.empty((layers, positions, top_k), dtype='<i4')
    offsets = [0] * layers
    with path.open('rb') as f:
        while header := f.read(8):
            if len(header) != 8:
                raise ValueError('truncated trace header')
            layer, n = struct.unpack('<II', header)
            if layer >= layers or not n or offsets[layer] + n > positions:
                raise ValueError('invalid trace layer or position count')
            start = offsets[layer]
            for data in (x, routes):
                block = data[layer, start:start + n]
                if f.readinto(block) != block.nbytes:
                    raise ValueError('truncated trace payload')
            offsets[layer] += n
    if any(n != positions for n in offsets):
        raise ValueError('incomplete layer or mismatched activation lengths')
    return x, routes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('teacher', type=Path)
    p.add_argument('trace', type=Path)
    p.add_argument('--log', type=Path, help='Edge0 --show-ids JSONL override')
    p.add_argument('--layers', type=int, default=40)
    p.add_argument('--width', type=int, default=2048)
    p.add_argument('--top-k', type=int, default=8)
    p.add_argument('--min-cosine', type=float, default=.95)
    p.add_argument('--min-overlap', type=float, default=.85)
    p.add_argument('--out', type=Path, help='new JSON report (default: stdout)')
    a = p.parse_args(argv)
    if min(a.layers, a.width, a.top_k) <= 0 or not -1 <= a.min_cosine <= 1 or not 0 <= a.min_overlap <= 1:
        p.error('invalid trace dimensions or thresholds')
    with (a.teacher / 'manifest.jsonl').open(encoding='utf-8') as f:
        ids = json.loads(f.readline())['ids']
    with (a.log or a.trace.with_suffix('.jsonl')).open(encoding='utf-8') as f:
        ref = next((r for r in map(json.loads, f) if 'input_ids' in r), None)
    # The last sampled token has not gone through another forward pass.
    if not ids or ref is None or ids != ref['input_ids'] + ref['generated_ids'][:-1]:
        p.error('different input IDs or missing run')
    shape = len(ids), a.layers, a.width, a.top_k
    x, routes = read_trace(a.teacher / '0.bin', *shape)
    y, other = read_trace(a.trace, *shape)
    cosine, overlap = [], []
    for u, v, r, s in zip(x, y, routes, other):
        with np.errstate(all='ignore'):
            score = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        if not np.isfinite(score).all():
            raise SystemExit('non-finite activation cosine')
        cosine.append(float(score.mean()))
        overlap.append(float((r[:, :, None] == s[:, None, :]).any(-1).mean()))
    report = dict(positions=len(ids), cosine=cosine, **{f'top{a.top_k}': overlap})
    if a.out:
        with a.out.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
    else:
        print(json.dumps(report))
    if min(cosine) < a.min_cosine or min(overlap) < a.min_overlap:
        raise SystemExit('activation or routing distribution drift')


if __name__ == '__main__':
    main()
