"""发布配置的 IQ2_S + BF16 n-gram 表。只更换表，使用已有评测的题序和种子。"""
from server import ROOT,DATA,EXE,RUN,server
from suite import digest
import subprocess,sys,time
from control import active
from prepare import get
UP=DATA/'upstream/ngram/Qwen4-35B-A3B-ngram-BF16.gguf'
SHA='7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49'
REV='5ad37d0645bfce69cab202c1077fad1243e25bed'
URL='https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/'+REV+'/ngram/'+UP.name
def main():
    if active():
        print('当前有其他生成任务，请等待结束或在本题完成后暂停。')
        return
    get(URL,UP,SHA)
    (RUN/'STOP').unlink(missing_ok=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'tools/suite.py'),'--verify','--with-upstream'],check=True)
if __name__=='__main__':main()
