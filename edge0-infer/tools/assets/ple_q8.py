"""流式将 GSQ 的真实 F16 PLE 转成 Q8_0。新目录与主模型使用硬链接，不覆盖原件。"""
import argparse
import csv
import json
import math
from pathlib import Path
import os
import shutil
import struct
import subprocess
import tempfile

from format_gguf import Reader, Value, align, _write_string, _write_value
from qwen4_gsq import validate, ROLES
from check_assets import write_catalog


def header(f, metadata, tensor):
    metadata = dict(metadata)
    metadata['general.file_type'] = Value(4, 7)
    metadata['general.quantization_version'] = Value(4, 2)
    f.write(struct.pack('<4sIQQ', b'GGUF', 3, 1, len(metadata)))
    for k, v in metadata.items():
        _write_string(f, k)
        f.write(struct.pack('<I', v.type))
        _write_value(f, v)
    _write_string(f, tensor.name)
    f.write(struct.pack('<IQQIQ', 2, *tensor.shape, 8, 0))
    alignment = metadata.get('general.alignment', Value(4, 32)).data
    f.write(bytes(align(f.tell(), alignment)-f.tell()))


def sample(before, after, n=1024):
    t, = before.tensors.values()
    u, = after.tensors.values()
    if t.type != 1 or u.type != 8 or t.shape != u.shape:
        raise ValueError('输入与输出布局不符')
    se = ss = peak = 0.
    with before.path.open('rb') as a, after.path.open('rb') as b:
        for i in range(n):
            row = i*(t.shape[1]-1)//(n-1)
            a.seek(before.data_offset+t.offset+row*256)
            b.seek(after.data_offset+u.offset+row*136)
            for _ in range(4):
                src = struct.unpack('<32e', a.read(64))
                scale, *codes = struct.unpack('<e32b', b.read(34))
                if not math.isfinite(scale) or scale < 0 or -128 in codes:
                    raise ValueError('Q8_0 块非法')
                for x, q in zip(src, codes):
                    err = abs(x-q*scale)
                    if not math.isfinite(err) or err > 0.57*scale+4e-6:
                        raise ValueError('Q8_0 误差超过单块舍入上限')
                    peak = max(peak, err)
                    se += err**2
                    ss += x**2
    return dict(rows=n, relative_l2=math.sqrt(se/ss) if ss else 0., max_abs=peak)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--dest', type=Path)
    p.add_argument('--converter', type=Path, default=Path(__file__).resolve().parents[2]/'bin/ple-q8')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    src = a.model.resolve()
    dst = (a.dest or src.with_name(src.name+'-ple-q8')).absolute()
    if a.dry_run:
        print('F16 → Q8_0，目标目录', dst, '需约 22 GB 可用空间和主文件硬链接支持。')
        return
    if dst.exists() or not dst.parent.is_dir() or not a.converter.is_file():
        p.error('请检查转换程序和目标路径，目标必须是新目录')
    before = Reader(src/'ple.gguf')
    validate(Reader(src/'base.gguf'), before)
    t, = before.tensors.values()
    if t.type != 1 or before.path.stat().st_size != before.data_offset+t.offset+t.size:
        p.error('需要单表、无尾部数据的 F16 PLE')
    if shutil.disk_usage(dst.parent).free < 22_000_000_000:
        p.error('可用空间不足 22 GB')
    roles = dict(ROLES)
    with (src/'assets.tsv').open(encoding='utf8') as f:
        catalog = {r['role']: r['filename'] for r in csv.DictReader(f, delimiter='\t')}
    if 'prerouter' in catalog:
        roles['prerouter'] = 'prerouter.gguf'
    if roles != catalog:
        p.error('需要标准角色和文件名的已组装 GSQ 目录')
    with tempfile.TemporaryDirectory(dir=dst.parent) as work:
        output = Path(work)/'model'
        output.mkdir()
        for role, name in roles.items():
            if role not in ('ple', 'provenance'):
                os.link((src/name).resolve(strict=True), output/name)
        dest = output/'ple.gguf'
        print('开始流式转换，不改写输入文件。', flush=True)
        with before.path.open('rb') as f, dest.open('xb') as g:
            header(g, before.metadata, t)
            g.flush()
            f.seek(before.data_offset+t.offset)
            # Synchronize the raw descriptor independently of Python buffering.
            os.lseek(f.fileno(), before.data_offset+t.offset, os.SEEK_SET)
            subprocess.run([str(a.converter.resolve())], stdin=f, stdout=g, check=True)
        after = Reader(dest)
        validate(Reader(output/'base.gguf'), after)
        audit = sample(before, after)
        print('抽样误差', audit, '写入目录校验值…', flush=True)
        metadata = dict(conversion='F16 PLE to Q8_0', sample=audit,
                        original=json.loads((src/'provenance.json').read_bytes()))
        (output/'provenance.json').write_text(json.dumps(metadata), encoding='utf8')
        write_catalog(output, roles)
        output.rename(dst)
    print('完成', dst)


if __name__ == '__main__':
    main()
