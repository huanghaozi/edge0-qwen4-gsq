"""离线测试：调度、题目配对、计分、词表尾块与侧车布局。"""
from suite import schedule,verify
from status import render,BENCH
from server import DATA
import hashlib,math
def tests():
    from duplicates import test
    test()
    jobs=list(schedule({k:x[1] for k,x in BENCH.items()},{k:x[2] for k,x in BENCH.items()}))
    assert len(jobs)==len(set(jobs))==1419 and jobs[0][:3]==('gpqa',78,0)
    assert len(set(t[:2] for t in jobs[:403]))==403 and len({t[-1] for t in jobs})==1419
    assert sum(4 if i<3 or i==39 else 2 if i<=34 and i%2==0 else 3 for i in range(40))==108
    rows=[dict(task=k,index=i,repeat=j,seed=seed,prompt_hash=str(i),llama='test',protocol='test',
        mode=mode,score=int(mode=='gsq'),usage={'completion_tokens':42},seconds=1,finish='stop')
        for k,i,j,seed in jobs for mode in ['rapid','gsq']]
    assert render(rows).count('| -100.00 |')==3
    up=[dict(r,mode='bfple',score=0) for r in rows if r['mode']=='gsq']
    extra=render(rows+up)
    assert extra.count('| +100.00 |')==3 and '4257 / 4257' in extra
    rows[0]['score']=None
    assert render(rows).count('| -100.00 |')==2
    broken=rows[2:4]
    broken[0]['seed']+=1
    try:render(broken)
    except AssertionError:pass
    else:raise AssertionError('未拒绝不匹配的随机种子')
    with (DATA/'q8-dense.w4').open('rb') as f:
        head=f.read(65536).decode().split('\0')[0].splitlines()
        assert len(head)==436
        for line in head[1:]:
            name,k,m,n,off=line.split()
            k,m,n,off=map(int,(k,m,n,off))
            assert f.tell()==off and n==1 and k%32==0
            raw=f.read(144)
            for r in range(8):
                row=bytes(raw[16+32*(u//4)+4*r+u%4]^136 for u in range(16))
                q=[(b&15)-8 for b in row]+[(b>>4)-8 for b in row]
                for j in range(32):
                    v=raw[16+32*((j%16)//4)+4*r+j%4]
                    v=(v>>(4 if j>=16 else 0))&15
                    assert q[j]==(v-16 if v>7 else v)
            f.seek(off+math.ceil(m/8)*(k//32)*144)
        assert f.tell()==1291927552
    assert divmod(248320//8,256)==(121,64)
    from judge import FILES, ROOT
    for name,h in FILES.items():
        b=(ROOT/'LiveCodeBench/lcb_runner/evaluation'/name).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(b).hexdigest()==h
    print('固定题序、种子、配对统计、435 张 W4 权重、判分器版本通过')
if __name__=='__main__':
    verify()
    tests()
