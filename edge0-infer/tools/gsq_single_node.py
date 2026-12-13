"""Strict single-node comparison only. Normal dual-node execution binds in C++."""
import ctypes
import os
from pathlib import Path
import platform
import sys


def numbers(spec):
    result=set()
    for item in spec.strip().split(','):
        bounds=list(map(int,item.split('-')))
        result.update(range(bounds[0],bounds[-1]+1))
    return result


def main():
    split=sys.argv[1]
    status=Path('/proc/self/status').read_text().splitlines()
    mem=numbers(next(line.split(':')[1] for line in status if line.startswith('Mems_allowed_list:')))
    cpus=os.sched_getaffinity(0)
    for node in sorted(mem) if split=='auto' else [int(split.split(':')[0])]:
        path=Path(f'/sys/devices/system/node/node{node}')
        if node not in mem or not (path/'cpulist').is_file(): continue
        allowed=cpus & numbers((path/'cpulist').read_text())
        if allowed and any('MemTotal:' in s and int(s.split()[-2]) for s in (path/'meminfo').read_text().splitlines()):
            break
    else: raise SystemExit('no allowed CPU and memory node')
    syscall={'aarch64':237,'x86_64':238}.get(platform.machine())
    if not syscall or ctypes.sizeof(ctypes.c_ulong)!=8: raise SystemExit('single-node control requires Linux ARM64 or x86_64')
    os.sched_setaffinity(0,allowed)
    mask=(ctypes.c_ulong*(node//64+1))()
    mask[node//64]=1<<(node%64)
    if ctypes.CDLL(None,use_errno=True).syscall(syscall,2 | (1<<15),mask,ctypes.c_ulong(len(mask)*64+1))!=0:
        raise SystemExit('single-node set_mempolicy: '+os.strerror(ctypes.get_errno()))
    print('Single-node baseline:',node,file=sys.stderr,flush=True)
    os.execvp(sys.argv[2],sys.argv[2:])


if __name__=='__main__': main()
