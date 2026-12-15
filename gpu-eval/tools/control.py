"""中文操作入口。"""
import sys,os,subprocess,socket,time
from server import ROOT,RUN
from pathlib import Path
def active():
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',56184));return False
        except OSError:return True
def run(name,*args):
    subprocess.run([sys.executable,'-u',str(ROOT/'tools'/name),*args],cwd=ROOT,check=True)
def main():
    stop=RUN/'STOP'
    op=sys.argv[1]
    if op=='run':
        if active():print('已有评测进行中，请查看进度。');return
        stop.unlink(missing_ok=True)
        run('suite.py','--verify')
        run('status.py')
    elif op=='status':
        print('队列运行中' if active() else '当前未检测到运行中的评测队列')
        run('status.py')
    elif op=='stop':
        stop.touch()
        print('已请求在本次生成保存后暂停。重新运行“开始或续跑”即可继续。')
    elif op=='lcb':
        run('judge.py')
        run('status.py')
    elif op=='check':
        run('selftest.py')
        run('tasks.py')
        if active():run('check_prompts.py')
    elif op=='recheck':run('recheck.py')
    elif op=='probe':
        if active():print('请在队列停止后单独运行性能测试。');return
        for mode in ('gsq','rapid'):run('server.py',mode,'135168','99')
if __name__=='__main__':main()
