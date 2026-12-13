"""Assemble Qwen4 GSQ directly from two GGUF files on the same volume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from asset_common import fail
from format_gguf import Reader

ROLES = {'base': 'base.gguf', 'ple': 'ple.gguf', 'model': 'model.json',
         'chat_template': 'chat_template.jinja', 'provenance': 'provenance.json'}
GGUF_FILES = ['base.gguf', 'ple.gguf']
TEXT_FILES = ['chat_template.jinja', 'model.json', 'provenance.json']
TEMPLATE = 'fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f'


def validate(base, ple):
    for key, value in {'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 41,
                       'qwen4exp.expert_count': 256, 'qwen4exp.expert_used_count': 8,
                       'tokenizer.ggml.pre': 'qwen4', 'tokenizer.ggml.model': 'gpt2'}.items():
        if key not in base.metadata or base.metadata[key].data != value:
            fail('incompatible', key)
    row = ple.tensors.get('per_layer_token_embd.weight')
    if len(ple.tensors) != 1 or not row or row.shape != (128, 160003584) or row.type not in (1, 8):
        fail('incompatible', 'expected complete F16 or Q8_0 PLE table')
    active = 0
    for layer in range(41):
        for name in ('gate', 'up', 'down'):
            key = f'blk.{layer}.ffn_{name}_exps.weight'
            t = base.tensors.get(key)
            if not t or t.shape != ((512, 2048, 256) if name == 'down' else (2048, 512, 256)):
                fail('incompatible', key)
            if layer < 40:
                active += t.size // 256 * 8
    if 'tokenizer.chat_template' not in base.metadata:
        fail('incompatible', 'missing Qwen4 chat template')
    template = base.metadata['tokenizer.chat_template'].data.encode()
    if hashlib.sha256(template).hexdigest() != TEMPLATE:
        fail('incompatible', 'unknown Qwen4 chat template')
    return template, active


def check(root, catalog_rows, report):
    roles = dict(ROLES)
    if 'prerouter' in catalog_rows:
        roles['prerouter'] = 'prerouter.gguf'
        validate_heads(root / 'prerouter.gguf', catalog_rows['base']['sha256'])
    if {k: v['filename'] for k, v in catalog_rows.items()} != roles:
        fail('invalid_manifest', 'incorrect Qwen4 roles')
    template, active = validate(*(Reader(root / f) for f in GGUF_FILES))
    if template != (root / ROLES['chat_template']).read_bytes():
        fail('incompatible', 'template differs from base')
    report.update(structure='passed', active_expert_bytes_per_token=active)


def validate_heads(path, base_hash):
    head = Reader(path)
    for key, expected in {'general.architecture': 'qwen4exp', 'general.type': 'prerouter',
                          'prerouter.base_sha256': base_hash, 'prerouter.owners': list(range(6, 39)),
                          'prerouter.top_k': 8, 'prerouter.feed_forward_length': 512}.items():
        if key not in head.metadata or head.metadata[key].data != expected:
            fail('incompatible', key)
    shapes = {'fc1': (2560, 512), 'fc2': (512, 256), 'linear_init': (2560, 256)}
    expected = {f'blk.{layer}.prerouter_{key}.weight': (1, shape)
                for layer in range(6, 39) for key, shape in shapes.items()}
    if {k: (t.type, t.shape) for k, t in head.tensors.items()} != expected:
        fail('incompatible', 'expected 33 Qwen4 prerouter heads')


def main():
    from check_assets import write_catalog
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'ple', 'destination'):
        p.add_argument(name, type=Path)
    p.add_argument('--prerouter', type=Path)
    a = p.parse_args()
    if a.destination.exists():
        p.error('destination must be new')
    template, active = validate(Reader(a.base), Reader(a.ple))
    print('Active trunk expert bytes/token:', active, flush=True)
    # Same filesystem for atomic rename and hard links. Never spill model data to /tmp.
    with TemporaryDirectory(dir=a.destination.parent) as tmp:
        root = Path(tmp) / 'assets'
        root.mkdir()
        for path, name in zip((a.base, a.ple), GGUF_FILES):
            os.link(path.resolve(strict=True), root / name)
        (root / ROLES['model']).write_text(json.dumps({'format_version': 1, 'architecture': 'qwen4_gsq'}))
        (root / ROLES['chat_template']).write_bytes(template)
        (root / ROLES['provenance']).write_text(json.dumps({'base': a.base.name, 'ple': a.ple.name,
                                                           'conversion': 'unmodified GGUF hard links'}))
        roles = dict(ROLES)
        if a.prerouter:
            roles['prerouter'] = 'prerouter.gguf'
            os.link(a.prerouter.resolve(strict=True), root / roles['prerouter'])
        write_catalog(root, roles)
        if a.prerouter:
            import csv
            with (root/'assets.tsv').open(encoding='utf8') as f:
                base_hash=next(r['sha256'] for r in csv.DictReader(f,delimiter='\t') if r['role']=='base')
            validate_heads(root/roles['prerouter'],base_hash)
        root.rename(a.destination)


if __name__ == '__main__':
    main()
