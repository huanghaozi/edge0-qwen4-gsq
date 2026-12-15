"""只下载固定版本。GPU 和 ARM 用相同的主权重，PLE 使用原版 Q8_0 文件头。"""
from pathlib import Path
import sys,os,subprocess,hashlib,shutil,tarfile
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
def get(url,path,sha):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.part')
    if not path.exists():
        subprocess.run(['curl.exe','--retry','4','--fail','--location','--continue-at','-','--output',str(tmp),url],check=True)
    target=path if path.exists() else tmp
    with target.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError(f'校验失败 {target}，请先检查文件来源。')
    if target==tmp:os.replace(tmp,path)
    print('SHA256 OK',path,flush=True)
def source(repo,rev,archive,sha,dest):
    if (Path(dest)/'.edge0-revision').is_file() and (Path(dest)/'.edge0-revision').read_text().strip()==rev:return
    get(f'https://codeload.github.com/{repo}/tar.gz/{rev}',archive,sha)
    target=Path(dest)
    if target.exists() and any(target.iterdir()):raise ValueError(f'为防止覆盖，目标目录必须为空 {target}')
    target.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as t:
        for m in t:
            if not m.isfile() or '/' not in m.name:continue
            m.name=m.name.split('/',1)[1]
            # 上游回归文件名包含 Windows 不接受的冒号和竖线，评测仅依赖库本身。
            if dest=='lighteval' and m.name.startswith('tests/'):continue
            t.extract(m,path=target,filter='data')
    (target/'.edge0-revision').write_text(rev)
def setup():
    source('huggingface/lighteval','b97a6533bec22c4184b88526366fdf5d73d502c9','light.tar.gz','c322fba5a41f9b3f85f978c62ffd295dd67c739da4fb7d1ccc87020fa5a8b627','lighteval')
    source('LiveCodeBench/LiveCodeBench','28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24','lcb.tar.gz','56c7c42aee979def86b69547ecd6d5a877a0e4940af8923bf4325ca0defecbaf','LiveCodeBench')
    py=ROOT/'.eval/Scripts/python.exe'
    if not py.exists():subprocess.run(['uv','venv','.eval','--python','3.12'],check=True)
    subprocess.run(['uv','pip','install','--python',str(py),'-r','requirements-win.txt','./lighteval'],check=True)
    subprocess.run([str(py),__file__,'data'],check=True)
    subprocess.run([str(py),'tools/tasks.py'],check=True)
def data():
    from huggingface_hub import hf_hub_download
    from server import MODEL, DATA
    DATA.mkdir(exist_ok=True)
    if not (DATA/'gpqa.csv').exists():
        f=hf_hub_download('Idavidrein/gpqa',filename='gpqa_diamond.csv',repo_type='dataset',revision='83022cefff930aea54f654c0b282e74b9eeda5c6')
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!='41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305':raise ValueError('GPQA 文件不符')
        shutil.copyfile(f,DATA/'gpqa.csv')
    hf='https://huggingface.co/'
    get(hf+'datasets/yentinglin/aime_2025/resolve/6f71d77b0b89b9dabe07ab466c51df33f514df7f/data/train-00000-of-00001-243207c6c994e1bd.parquet',DATA/'aime.parquet','b74b507c1a4de7c9fafd2c83dfe2ef7b80579bcf0e0a754a1765db0f21c205fc')
    get(hf+'datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl',DATA/'test6.jsonl','bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5')
    get(hf+'huanghaozi/Qwen4-35B-A3B-GSQ-RCO-Edge0-Rapid/resolve/edfeea12a584dbec248aa22de2168ff825005c8e/q8-dense.w4',DATA/'q8-dense.w4','e80ce2270cf69706923b91d8203daff9a3c005e9d0d58dd0b854403a5c1048b8')
    base=hf+'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/'
    get(base+'Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf',MODEL/'base.gguf','d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11')
    get(base+'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf',MODEL/'ple.gguf','537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e')
def build():
    source('ggml-org/llama.cpp','1579b02545274244eb159d204218d8dfab37baf0','upstream.tar.gz','4dbb399c78926173db017bf6305c2293193d6701def327ecb886790ec8016862','src')
    subprocess.run([sys.executable,'tools/patch.py'],check=True)
    subprocess.run([str(ROOT/'build.cmd')],check=True)
if __name__=='__main__':{'setup':setup,'data':data,'build':build}[sys.argv[1]]()
