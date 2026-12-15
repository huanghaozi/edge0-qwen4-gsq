"""为 Qwen4-GSQ 生成单步解码专用的 W4 文件，保留原始 GGUF。"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import tempfile
import subprocess

from format_gguf import Reader

HEADER = 65536


def spans(base):
    out = HEADER
    lines, work = [], []
    for name, tensor in sorted(base.tensors.items()):
        if name.startswith('blk.40.') or name == 'token_embd.weight' or tensor.type == 0:
            continue
        if len(tensor.shape) not in (2, 3) or tensor.shape[0] % 32:
            continue
        k, m = tensor.shape[:2]
        n = tensor.shape[2] if len(tensor.shape) == 3 else 1
        if n != 1:
            continue
        if not (32 <= k <= 8192 and 1 <= m <= 248320 and n == 1):
            raise ValueError(name)
        lines.append(f'{name} {k} {m} {n} {out}')
        work.append(f'{tensor.type} {base.data_offset+tensor.offset} {k} {m} {n} {out}')
        out += ((m+7)//8)*(k//32)*144*n
    return lines, work, out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path(os.getenv('MODEL','/storage/models/gsq')))
    p.add_argument('--dest', type=Path)
    p.add_argument('--converter',type=Path, default=Path(__file__).resolve().parents[2]/'bin/gsq-pack')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    src=a.model.resolve()
    target=(a.dest or src.with_name(src.name+'-dense.w4')).absolute()
    base=src/'base.gguf'
    with (src/'assets.tsv').open(encoding='utf8') as f:
        row,=[r for r in csv.DictReader(f,delimiter='\t') if r['role']=='base']
    if row['filename'] != base.name or int(row['bytes']) != base.stat().st_size:
        p.error('主权重与目录不一致')
    lines, work, size=spans(Reader(base))
    header=('GSQW4v1 '+row['sha256']+' '+str(len(lines))+'\n'+'\n'.join(lines)+'\n').encode('ascii')
    if not lines or len(header)>HEADER or len(lines)>1024:
        p.error('无法打包此架构')
    print(f'{len(lines)} 个矩阵，占 {size/1e9:.3f} GB。目标 {target}',flush=True)
    if a.dry_run:
        return
    if target.exists() or not a.converter.is_file() or shutil.disk_usage(target.parent).free < size+128_000_000:
        p.error('请确认打包工具和剩余空间，目标必须是新文件')
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path=Path(tmp)/'packed'
        with path.open('xb') as out:
            out.write(header)
            os.posix_fallocate(out.fileno(),0,size)
        subprocess.run([str(a.converter.resolve()),str(base),str(path)],input=('\n'.join(work)+'\n').encode(),check=True)
        os.link(path,target)
    print('完成',target)


if __name__=='__main__':
    main()
