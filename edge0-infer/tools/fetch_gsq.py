"""Fetch on a connected machine, or verify an offline transfer with --verify-only."""
import argparse
import hashlib
from pathlib import Path
import subprocess

BASE = 'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/'
HEAD = 'https://huggingface.co/huanghaozi/edge0-qwen4-gsq-prerouter/resolve/7791894820b635bcb170481c700ab0a8f14951a7/'
FILES = [
    ('base.gguf', BASE+'Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf', 13386391840, 'd7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11'),
    ('ple.gguf', BASE+'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf', 21760487616, '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e'),
    ('prerouter.gguf', HEAD+'qwen4-gsq-domain-v2.gguf', 138419520, 'cace96e80d71677ee40bcc211ffa753f0bbc23aecc0bd75e55bcae2276d850a2'),
]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--prerouter',action='store_true')
    a=p.parse_args()
    if not a.verify_only:
        a.directory.mkdir(parents=True,exist_ok=True)
    for name,url,size,digest in FILES[:3 if a.prerouter else 2]:
        target=a.directory/name
        src=target
        if not target.exists() and not a.verify_only:
            src=target.with_suffix('.gguf.part')
            if src.is_symlink(): p.error(f'refusing symlink {src}')
            if not src.exists() or src.stat().st_size<size:
                subprocess.run(['curl','-q','--fail','--location','--proto','=https','--retry','4',
                                '-C','-','-o',str(src),url+'?download=true'],check=True)
        if not src.is_file() or src.stat().st_size!=size: p.error(f'missing or incorrect size: {src}')
        h=hashlib.sha256()
        with src.open('rb') as f:
            for block in iter(lambda:f.read(8<<20),b''): h.update(block)
        if h.hexdigest()!=digest: p.error(f'SHA-256 mismatch: {src}')
        if src!=target: src.rename(target)
        print(name,digest,flush=True)


if __name__=='__main__': main()
