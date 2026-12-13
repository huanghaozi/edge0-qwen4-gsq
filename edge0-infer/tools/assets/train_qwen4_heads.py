#!/usr/bin/env python3
"""Train Qwen4 prerouter heads from independent binary traces (requires PyTorch).

Example: python train_qwen4_heads.py --assets assets --train a.bin b.bin
    --eval c.bin --out prerouter.gguf --device cuda
Each file starts at position zero. A record is little-endian uint32 layer,n,
float32 x[n,2048], int32 ids[n,8]. Blocks concatenate separately by layer.
"""

import argparse
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path
import random
import re
import struct

import numpy as np
import torch
from torch import nn

from format_gguf import F16, Value, write


D, E, K, H = 2048, 256, 8, 512
OWNERS = list(range(6, 39))
CHUNK = 4096


def base_sha256(assets):
    with (assets / 'assets.tsv').open(encoding='utf-8', newline='') as f:
        bases = [row for row in csv.DictReader(f, delimiter='\t') if row.get('role') == 'base']
    if (len(bases) != 1 or bases[0].get('filename') != 'base.gguf'
            or not re.fullmatch('[0-9a-fA-F]{64}', bases[0].get('sha256') or '')):
        raise ValueError('assets.tsv must contain one base.gguf with a valid SHA256')
    return bases[0]['sha256'].lower()


class Trace:
    def __init__(self, path):
        self.path = path
        self.ends = [[] for _ in range(40)]
        self.offsets = [[] for _ in range(40)]
        size = path.stat().st_size
        counts = [0] * 40
        with path.open('rb') as f:
            while header := f.read(8):
                if len(header) != 8:
                    raise ValueError(f'{path}: truncated header')
                layer, n = struct.unpack('<II', header)
                if layer >= 40 or not n or f.tell() + n * (D + K) * 4 > size:
                    raise ValueError(f'{path}: invalid or incomplete block layer={layer} n={n}')
                self.offsets[layer].append((f.tell(), f.tell() + n * D * 4))
                counts[layer] += n
                self.ends[layer].append(counts[layer])
                f.seek(n * (D + K) * 4, 1)
        self.n = counts[6]
        if self.n < 3 or any(n != self.n for n in counts[6:]):
            raise ValueError(f'{path}: layers 6..39 must have equal lengths >= 3: {counts}')

    def rows(self, f, layer, start, stop, ids=False):
        # A slice can cross multiple blocks, even with different cuts on adjacent layers.
        width = K if ids else D
        data = np.empty((stop - start, width), dtype='<i4' if ids else '<f4')
        ends = self.ends[layer]
        i = bisect_right(ends, start)
        pos = start
        while pos < stop:
            end = min(stop, ends[i])
            within = pos - (ends[i - 1] if i else 0)
            f.seek(self.offsets[layer][i][ids] + within * width * 4)
            view = data[pos - start:end - start]
            if f.readinto(view) != view.nbytes:
                raise ValueError(f'{self.path}: truncated trace')
            pos, i = end, i + 1
        if ids:
            if data.min() < 0 or data.max() >= E or not np.diff(np.sort(data), axis=1).all():
                raise ValueError(f'{self.path}: invalid or repeated expert IDs on layer {layer}')
            return torch.from_numpy(data).long()
        if not np.isfinite(data).all():
            raise ValueError(f'{self.path}: nonfinite input on layer {layer}')
        return torch.from_numpy(data)


def multi_hot(ids):
    return torch.zeros((len(ids), E), device=ids.device).scatter_(1, ids, 1.)


def batches(traces, layer, args, training):
    # Drop the first and last position per file, not per block. Read one
    # extra token on either side of each chunk for history and labels.
    chunks = [(trace, t) for trace in traces for t in range(1, trace.n - 1, CHUNK)]
    if training:
        random.shuffle(chunks)
    for trace, t in chunks:
        end = min(t + CHUNK, trace.n - 1)
        with trace.path.open('rb') as f:
            x = trace.rows(f, layer, t, end).to(args.device)
            owner = trace.rows(f, layer, t - 1, end, ids=True).to(args.device)
            target = trace.rows(f, layer + 1, t - 1, end + 1, ids=True).to(args.device)
        scale = x.square().mean(dim=1, keepdim=True) + 1e-6
        if not torch.isfinite(scale).all():
            raise ValueError(f'{trace.path}: RMS overflow on layer {layer}')
        previous = owner[:-1] if args.previous_layer == 'owner' else target[:-2]
        features = torch.cat((x * scale.rsqrt(), multi_hot(owner[1:]), multi_hot(previous)), dim=1)
        indices = torch.randperm(len(x), device=args.device) if training else torch.arange(len(x), device=args.device)
        for i in indices.split(args.batch_size):
            yield features[i], target[i + 2], target[i], target[i + 1]


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D + 2 * E, H, bias=False)
        self.fc2 = nn.Linear(H, E, bias=False)
        self.linear_init = nn.Linear(D + 2 * E, E, bias=False)

    def forward(self, x):
        return self.fc2(nn.functional.gelu(self.fc1(x), approximate='none')) + self.linear_init(x)


def train_head(layer, train, args):
    head = Head().to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    # Small pilots fit one owner's features in VRAM. Shuffle across prompts rather
    # than taking an optimizer step on a single topic at a time.
    cached = None
    if sum(t.n for t in train) <= 32768:
        data = [(x, y) for x, y, _, _ in batches(train, layer, args, False)]
        cached = tuple(torch.cat(parts) for parts in zip(*data))
        del data
    for epoch in range(args.epochs):
        if cached is not None:
            order = torch.randperm(len(cached[0]), device=args.device)
            steps = ((cached[0][i], cached[1][i]) for i in order.split(args.batch_size))
        else:
            steps = ((x, y) for x, y, _, _ in batches(train, layer, args, True))
        for x, labels in steps:
            optimizer.zero_grad(set_to_none=True)
            scores = head(x)
            loss = -scores.log_softmax(dim=1).gather(1, labels).mean()
            if not torch.isfinite(loss):
                raise ValueError(f'layer {layer} epoch {epoch}: nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    # Evaluate the same rounded weights that will be deployed, accumulating in FP32.
    head.eval().half().float()
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError(f'layer {layer}: weights not representable as finite F16')
    return head


@torch.no_grad()
def evaluate(head, layer, traces, args):
    counts = np.zeros(4, dtype=np.int64)
    for x, labels, previous, current in batches(traces, layer, args, False):
        scores = head(x)
        if not torch.isfinite(scores).all():
            raise ValueError(f'layer {layer}: nonfinite evaluation logits')
        truth = multi_hot(labels)
        predictions = (scores.topk(K).indices, previous, current)
        counts += [labels.numel(), *(int(truth.gather(1, p).sum()) for p in predictions)]
    return counts


def report(name, counts):
    total, hits, prev, current = counts
    print(f'{name} eval_rows={total // K} recall@8={hits / total:.6f} '
          f'target_t-1={prev / total:.6f} target_t={current / total:.6f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--eval', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True, help='new GGUF file')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--previous-layer', choices=['owner', 'target'], default='owner',
                        help='history at t-1: original owner L or experimental target L+1')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('epochs, batch size, threads and lr must be finite and positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA/ROCm device not available')
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error('--out must be a new file in an existing directory')
    paths = args.train + args.eval
    if len({(s.st_dev, s.st_ino) for s in map(Path.stat, paths)}) != len(paths):
        parser.error('train and eval must use distinct files without duplicates')
    metadata = {
        'general.architecture': Value(8, 'qwen4exp'),
        'general.type': Value(8, 'prerouter'),
        'prerouter.base_sha256': Value(8, base_sha256(args.assets)),
        'prerouter.previous_layer': Value(8, args.previous_layer),
        'prerouter.top_k': Value(4, K),
        'prerouter.feed_forward_length': Value(4, H),
        'prerouter.owners': Value(9, OWNERS, 4),
        'prerouter.lora_rank': Value(4, 0),
        'prerouter.lora_alpha': Value(6, 0.),
    }
    train = [Trace(p) for p in args.train]
    held_out = [Trace(p) for p in args.eval]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    print(f'device={args.device} previous={args.previous_layer} train_rows={sum(t.n - 2 for t in train)}', flush=True)
    totals = np.zeros(4, dtype=np.int64)
    summary = {'config': vars(args), 'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
               'base_sha256': base_sha256(args.assets), 'train_rows_per_head': sum(t.n - 2 for t in train),
               'counts_order': ['total_ids', 'matched_ids', 'target_t_minus_1', 'target_t'], 'owners': {}}
    tensors = []
    for layer in OWNERS:
        head = train_head(layer, train, args)
        counts = evaluate(head, layer, held_out, args)
        totals += counts
        summary['owners'][layer] = counts.tolist()
        report(f'owner={layer}', counts)
        for name, weight in head.state_dict().items():
            payload = weight.cpu().numpy().astype('<f2').tobytes()
            tensors.append((f'blk.{layer}.prerouter_{name}', tuple(reversed(weight.shape)), F16, payload))
        del head
    write(args.out, metadata, tensors)
    summary['total'] = totals.tolist()
    with args.out.with_suffix('.metrics.json').open('x', encoding='utf8') as stream:
        json.dump(summary, stream, indent=2, default=str)
    report('all', totals)


if __name__ == '__main__':
    main()
