"""LiveCodeBench 仅在一次性、无网络、无宿主机挂载的本地 Linux 容器里执行。"""
from pathlib import Path
import hashlib, tempfile, shutil, subprocess, sys, json, time, os
from server import ROOT, RUN, DATA
IMAGE='edge0-lcb:v6-28fef95'
FILES={'testing_util.py':'b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2',
       'compute_code_generation_metrics.py':'073f388cc78bf0eb0ad35eaeb8bb509c0a3664963e5305d2be13d6b6eb6f3d21',
       'pass_k_utils.py':'6af3ee55d40f96fa06fa511bd5e43d94b19604750e82454b4b3c1f45c5199010'}
def docker(*args,**kw):
    # 固定 Docker Desktop 本地 Linux 管道，不使用远程 context。
    return subprocess.run(['docker','--host','npipe:////./pipe/dockerDesktopLinuxEngine',*args],**kw)
def ready():
    return docker('image','inspect',IMAGE,capture_output=True,timeout=7).returncode==0
def build():
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for name,sha in FILES.items():
            raw=(ROOT/'LiveCodeBench/lcb_runner/evaluation'/name).read_bytes().replace(b'\r\n',b'\n')
            if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('LCB 源文件版本不符 '+name)
            (d/name).write_bytes(raw)
        shutil.copyfile(ROOT/'tools/worker.py',d/'worker.py')
        (d/'Dockerfile').write_text("""FROM python:3.11-slim
RUN pip install --no-cache-dir numpy==1.26.4 tqdm==4.67.1 sortedcontainers==2.4.0
WORKDIR /app
COPY testing_util.py compute_code_generation_metrics.py pass_k_utils.py /app/lcb_runner/evaluation/
COPY worker.py /app/
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
USER 65534:65534
ENTRYPOINT ["python","/app/worker.py"]
""",'utf8')
        docker('build','--tag',IMAGE,str(d),check=True,timeout=600)
def grade(rec,code,timeout=1800):
    payload={k:rec[k] for k in ['metadata','private_test_cases','public_test_cases']}
    payload['code']=code
    name='edge0-lcb-'+os.urandom(8).hex()
    try:
        p=docker('run','--rm','--name',name,'-i','--network=none','--cap-drop=ALL','--security-opt=no-new-privileges',
           '--memory=4g','--memory-swap=4g','--cpus=2','--pids-limit=48','--read-only','--user=65534:65534',
           '--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=128m','--log-driver=none',IMAGE,
           input=json.dumps(payload).encode(),timeout=timeout,capture_output=True)
    except subprocess.TimeoutExpired:
        docker('rm','--force',name,capture_output=True,timeout=8)
        raise
    last=p.stdout.rstrip().split(b'\n')[-1]
    if p.returncode or last not in (b'LCB_RESULT=1',b'LCB_RESULT=0'):
        raise RuntimeError('容器或判分器异常，保留为待判，退出码 '+str(p.returncode))
    return int(last[-1:])
def check():
    demo={'public_test_cases':json.dumps([dict(input='3\n',output='9\n')]),'private_test_cases':'[]','metadata':'{}'}
    if grade(demo,'print(int(input())**2)')!=1 or grade(demo,'print(2)')!=0:raise RuntimeError('判分自测失败')
    print('容器正反样例通过',flush=True)
def main():
    auto='--next' in sys.argv
    marks=RUN/'marks';marks.mkdir(exist_ok=True)
    todo=[p for p in sorted((RUN/'private').glob('*-lcb6-*.json')) if not (marks/p.name).exists()]
    if auto and not todo:return
    if not ready():
        if auto:raise SystemExit(2)
        build()
    if not auto:check()
    if not todo:return
    data=(DATA/'test6.jsonl').read_bytes()
    if hashlib.sha256(data).hexdigest()!='bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5':raise ValueError('LCB 文件校验失败')
    raw=[s for s in data.splitlines() if s.strip()]
    for path in (todo[:1] if auto else todo):
        buf=path.read_bytes();r=json.loads(buf)
        score=grade(json.loads(raw[r['index']]),r['code'],40 if auto else 1800)
        target=marks/path.name
        tmp=target.with_suffix('.'+str(os.getpid())+'.tmp')
        tmp.write_text(json.dumps(dict(sha=hashlib.sha256(buf).hexdigest(),score=score)),encoding='utf8')
        os.replace(tmp,target)
        print(r['id'],score,flush=True)
if __name__=='__main__':main()
