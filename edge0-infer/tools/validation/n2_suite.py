"""双 NUMA N2 离线测试。默认串行跑完整套，在独立目录保存结果。"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

from tp_profile import choose

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
QUERY = '你好，请用中文介绍一下你自己。'
KEYS = ('attn_qkv_gate', 'ssm_out', 'hc_attn_down_inject', 'hc_ffn_down_inject',
        'hc_attn_up', 'hc_ffn_up', 'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps')
CASES = ('key', 'dense', 'scale', 'run')
STAGES = ('check', *CASES, 'parallel', 'ops', 'tp', 'sweep', 'perf', 'fusion')


def parse(argv=None):
    p = argparse.ArgumentParser(prog='bash n2.sh', description=__doc__)
    p.add_argument('stages', nargs='*', metavar='项目',
                   help='all 全套（默认），cases 原四组，或任选多项 ' + ' '.join(STAGES))
    p.add_argument('--model', type=Path, default=Path('/storage/models/gsq'), help='已组装的模型目录')
    p.add_argument('--dry-run', action='store_true', help='只打印计划，不读模型，不执行测试')
    p.add_argument('--no-perf', action='store_true', help='不运行 Linux perf')
    p.add_argument('--short', action='store_true', help='fusion 只做短测，不跑 627 输入长测')
    p.add_argument('--dual', action='store_true', help='fusion 长测使用双节点专家投影和词表切分，固定 32 槽')
    p.add_argument('--runs', type=int, default=3, help='fusion 长测每种模式轮数，默认 3')
    p.add_argument('--dense-csv', type=Path, help='复用本机同模型的 16 线程 dense.csv，省去全扫描')
    a = p.parse_args(argv)
    wanted = set()
    for item in a.stages or ['all']:
        if item not in (*STAGES, 'all', 'cases'):
            p.error('未知项目 ' + item)
        wanted.update(STAGES if item == 'all' else CASES if item == 'cases' else [item])
    if 'tp' in wanted:
        wanted.add('dense')
    if a.no_perf:
        wanted.discard('perf')
    if not wanted or a.runs < 1:
        p.error('至少选择一项测试，轮数必须为正')
    if a.dual and 'fusion' not in wanted:
        p.error('--dual 用于 fusion，短测对照请直接使用 parallel')
    if a.dual:
        wanted.add('parallel')
    a.stages = [k for k in STAGES if k in wanted]
    a.model = a.model.resolve()
    return a


def snapshot(path):
    """Only counters and allowed CPU/node lists. Never dump host identifiers or environment."""
    counters = {}
    for src, prefixes in [
            ('/proc/self/status', ('Cpus_allowed_list:', 'Mems_allowed_list:')),
            ('/proc/stat', ('cpu ',)), ('/proc/meminfo', ('MemAvailable:', 'SwapFree:', 'Cached:')),
            *[('/proc/pressure/' + s, ('some ', 'full ')) for s in ('cpu', 'io', 'memory')],
            *[('/sys/fs/cgroup/' + s, ('',)) for s in ('cpu.max', 'cpu.stat', 'memory.max', 'memory.current')]]:
        try:
            counters[src] = [s for s in Path(src).read_text().splitlines() if s.startswith(prefixes)]
        except OSError:
            pass
    path.write_text(json.dumps(counters, indent=2), encoding='utf8')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def validate_run(path):
    text = path.read_text(encoding='utf8', errors='replace')
    if not any('NUMA: selected nodes' in s and 'strict)' in s for s in text.splitlines()):
        raise ValueError('未确认严格双 NUMA 放置')
    rows = [json.loads(s) for s in text.splitlines() if s.startswith('{"stop_reason"')]
    if len(rows) != 1 or not rows[0]['state_valid'] or not rows[0]['input_complete'] or rows[0]['generated_count'] < 2:
        raise ValueError('推理未产生有效解码窗口')
    return rows[0]


class Suite:
    def __init__(self, args, out):
        self.args, self.out = args, out
        self.bin = Path(os.environ.get('EDGE0_BIN_DIR', ROOT / 'bin')).resolve()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('EDGE0_')}
        self.env.update(EDGE0_TMPDIR=str(out), TMPDIR=str(out), TMP=str(out), TEMP=str(out),
                        PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', EDGE0_QWEN4_FUSION='off')
        self.lines = ['# 双 NUMA 运行报告', '', '仅 fusion 长测用于核对 20 tok/s。其余均为诊断。', '']
        self.files = set()
        self.dense_csv = args.dense_csv or out / 'dense.csv'

    def note(self, message):
        print(message, flush=True)
        self.lines.append('- ' + message)

    def command(self, args, filename, *, split=False, env=None, timeout=None):
        cmd = list(map(str, args))
        log = self.out / filename
        print('  →', filename, flush=True)
        if self.args.dry_run:
            print('   ', shlex.join(cmd))
            return log
        with (self.out / 'commands.log').open('a', encoding='utf8') as f:
            print(filename, shlex.join(cmd), file=f, flush=True)
        with log.open('xb') as dest:
            if split:
                with log.with_suffix('.stderr').open('xb') as err:
                    subprocess.run(cmd, env=env or self.env, stdout=dest, stderr=err, check=True, timeout=timeout)
            elif cmd[0] == sys.executable:
                # Show progress during multi-run comparisons. The drivers time out each child.
                with subprocess.Popen(cmd, env=env or self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as driver:
                    for line in driver.stdout:
                        dest.write(line)
                        dest.flush()
                        if not line.startswith((b'NUMA:', b'GSQ_PROFILE ')):
                            print('    ' + line.decode('utf8', errors='replace').rstrip(), flush=True)
                    if driver.wait():
                        raise subprocess.CalledProcessError(driver.returncode, cmd)
            else:
                subprocess.run(cmd, env=env or self.env, stdout=dest, stderr=subprocess.STDOUT,
                               check=True, timeout=timeout)
        return log

    def check(self):
        self.command([self.bin/'edge0-infer', 'info', '--verbose', '--probe'], 'info.log')
        for name in ('fusion-check', 'policy-check', 'dot-check'):
            if name != 'fusion-check' and not (self.bin/name).is_file() and not self.args.dry_run:
                self.note(name + ' 未随此架构提供，已跳过')
                continue
            self.command([self.bin/name] + (['500'] if name == 'dot-check' else []), name + '.log')

    def matrix(self, name, threads, warmup, iters, *options):
        path = self.command([self.bin/'edge0-matrix-bench', '--model', self.args.model/'base.gguf',
                             *options, '--threads', threads, '--warmup', warmup, '--iters', iters],
                            name + '.csv', split=True)
        if not self.args.dry_run:
            rows = read_csv(path)
            if not rows or any(int(r['threads_per_node']) != threads or float(r['ab_max_abs']) != 0
                               or r['node_a'] == r['node_b'] for r in rows):
                raise ValueError(f'{name} 矩阵数据无效')
            expected = [options[i+1] for i, v in enumerate(options) if v == '--tensor']
            if expected and [r['tensor'] for r in rows] != expected:
                raise ValueError(f'{name} 缺少张量')
            self.files.add(path)
        return path

    def key(self):
        tensors = [v for k in KEYS for v in ('--tensor', f'blk.0.{k}.weight')]
        self.matrix('key-matrices', 16, 10, 50, *tensors, '--expert', 3)

    def dense(self):
        if self.args.dense_csv:
            if not self.args.dry_run:
                choose([self.dense_csv], 16, 8)
            self.note('复用指定的 dense.csv，原文件保持不变')
        else:
            self.matrix('dense', 16, 5, 30, '--all-dense')

    def scale(self):
        for t in range(2, 17, 2):
            path = self.matrix(f'head-{t}', t, 5, 50, '--tensor', 'output.weight')
            if not self.args.dry_run:
                with (self.out/'edge0-thread-scale.log').open('a', encoding='utf8') as f:
                    print(f'===== THREADS={t} =====', file=f)
                    f.write(path.read_text(encoding='utf8'))

    def infer(self, tp):
        return [self.bin/'edge0-infer', 'run', '--model', self.args.model, '--device', 'cpu',
                '--threads', 8, '--prefill-threads', 8, '--memory-budget', 10000000000,
                '--model-option', 'experts=slots', '--model-option', 'expert_slots=64',
                '--model-option', 'tensor_parallel=' + tp, '--thinking', 'off', '--temperature', 0,
                '--presence-penalty', 0, '--max-tokens', 32, '--user', QUERY, '--verbose']

    def run(self):
        log = self.command(self.infer('dense'), 'edge0-dense-8.log')
        if not self.args.dry_run:
            row = validate_run(log)
            rate = row['request_summary']['decode_tokens_per_second']
            self.note(f"8 线程 dense 中文短测生成 {row['generated_count']} 个 token，解码 {rate:.3f} tok/s")

    def parallel(self):
        from fusion_ab import audit, profile_rows
        folder = self.out/'parallel'
        if not self.args.dry_run:
            folder.mkdir()
        baseline = None
        rejected = []
        # Single-variable steps after pin16. The last two trials differ only in expert placement/dispatch.
        for name, threads, tp, fusion in [('base16', 16, 'off', 'off'), ('pin16', 16, 'off', 'off'),
                                         ('pin8', 8, 'off', 'off'), ('exact8', 8, 'off', 'exact'),
                                         ('head8', 8, 'head', 'exact'), ('experts8', 8, 'experts', 'exact')]:
            env = dict(self.env, EDGE0_GSQ_PROFILE='1', EDGE0_QWEN4_FUSION=fusion)
            if name != 'base16':
                env.update(EDGE0_NUMA_PIN='1', EDGE0_QWEN4_SLOT_TRANSFERS='1')
            routes = folder/(name+'.routes')
            cmd = [self.bin/'edge0-infer', 'run', '--model', self.args.model, '--device', 'cpu',
                   '--threads', threads, '--prefill-threads', threads, '--memory-budget', 10000000000,
                   '--model-option', 'experts=slots', '--model-option', 'expert_slots=32',
                   '--model-option', 'tensor_parallel='+tp, '--thinking', 'off', '--temperature', 0,
                   '--presence-penalty', 0, '--max-tokens', 8, '--user', '你好，请用中文介绍一下你自己.',
                   '--verbose', '--out', folder/name, '--route-trace', routes]
            if tp != 'off':
                cmd += ['--model-option', 'tp_threads=8']
            log = self.command(cmd, f'parallel/{name}.stdout', split=True, env=env, timeout=1200).with_suffix('.stderr')
            if self.args.dry_run:
                continue
            row = validate_run(log)
            lines = log.read_text(encoding='utf8', errors='replace').splitlines()
            if name != 'base16' and (sum(s.startswith('NUMA: pinned graph pool') for s in lines) < 2 or
                                     any('failed to set affinity' in s for s in lines)):
                raise ValueError(name+' 未确认两边的工作线程绑核')
            if tp != 'off' and not any('NUMA: TP worker pools' in s for s in lines):
                raise ValueError(name+' 未启动 TP 工作线程')
            fused = profile_rows(folder, name, lines)
            current = audit(folder/name, routes, 10000000000)
            if baseline is None:
                baseline = current
            pairs = sum(int(r['calls']) for r in read_csv(folder/'ops.csv')
                        if r['test']==name and r['op']=='EXPERT_PAIR' and r['phase']=='decode')
            if pairs != (280 if tp=='experts' else 0) or fused != (1687 if fusion=='exact' else 0):
                raise ValueError(name+' 算子调用次数不符，请检查程序版本')
            if current != baseline:
                rejected.append(name)
                self.note(name+' 输入、输出、logits 或路由不一致，排除本组')
            else:
                secs = row['request_summary']['decode_seconds']
                self.note(f'{name} 一致，7 步诊断 {1000*secs/7:.2f} ms/步，双节点专家投影 {pairs} 次')
        if not self.args.dry_run:
            self.hotspots(folder)
            if rejected:
                raise ValueError('一致性检查失败 ' + ', '.join(rejected))

    def latency(self, name, threads, *opts, runs=2):
        folder = self.out / name
        self.command([sys.executable, HERE/'slot_latency.py', self.args.model, '--binary', self.bin/'edge0-infer',
                      '--out', folder, '--require-dual', '--threads', threads, '--slots', 64, '--tokens', 16,
                      '--runs', runs, '--user', QUERY, '--timeout', 1200, *opts], name + '.log')
        if self.args.dry_run:
            return
        summary = folder / 'summary.csv'
        rates = {}
        for r in read_csv(summary):
            if r['phase'] == 'decode':
                rates.setdefault(r['test'].split('-', 1)[1], []).append(float(r['decode_tok_s']))
        if not rates or any(len(values) != runs for values in rates.values()):
            raise ValueError(name + ' 缺少解码统计')
        self.files.add(summary)
        if '--ops' in opts:
            self.hotspots(folder)
        else:
            for k, values in rates.items():
                self.note(f'{name} {k} 短测中位数 {statistics.median(values):.3f} tok/s')

    def hotspots(self, folder):
        path = folder/'ops.csv'
        rows = [r for r in read_csv(path) if r['phase'] == 'decode']
        if not rows:
            raise ValueError('缺少解码算子记录')
        self.files.add(path)
        for label in sorted(set(r['test'] for r in rows)):
            top = sorted((r for r in rows if r['test'] == label), key=lambda r: -float(r['wall_ms']))[:5]
            self.note(f'{folder.name} {label} 解码热点（累计 ms） ' +
                      '、'.join(f"{r['op']} {float(r['wall_ms']):.2f}" for r in top))
        phases = folder / ('phases.csv' if folder.name in ('fusion', 'parallel') else 'summary.csv')
        self.files.add(phases)
        for r in read_csv(phases):
            if r['phase'] == 'decode' and int(r['steps']):
                ms = [float(r[k])*1000/int(r['steps']) for k in
                      ('inputs_ple_s', 'expert_load_s', 'graph_execute_s', 'other_forward_s')]
                self.note(f"{folder.name} {r['test']} 每步耗时（ms） 输入与 PLE {ms[0]:.2f}，"
                          f"专家准备与等待 {ms[1]:.2f}，图执行 {ms[2]:.2f}，其他 {ms[3]:.2f}")

    def ops(self):
        for t in (8, 16):
            self.latency(f'ops-{t}', t, '--ops', 2, runs=1)

    def tp(self):
        plan = self.out / 'tp-16-8.json'
        opts = ['--tp-threads', 8, '--tp', 'off', 'head']
        if self.args.dry_run:
            print('   ', self.dense_csv, '→', plan, '有入选矩阵时增加 auto')
            opts.extend(['auto', '--profile', plan])
        else:
            data = choose([self.dense_csv], 16, 8)
            plan.write_text(json.dumps(data, indent=2), encoding='utf8')
            self.files.add(plan)
            self.note(f"TP 选择 {len(data['selected'])}/{len(data['measurements'])} 个矩阵")
            if data['selected']:
                opts.extend(['auto', '--profile', plan])
            else:
                self.note('没有满足门槛的矩阵，跳过 auto，保留 off 与 head 对照')
        self.latency('abc', 16, *opts)

    def sweep(self):
        for t in (4, 8, 16):
            self.latency(f'local-{t}', t)
        self.latency('poll0', 8, '--poll', 0)
        self.latency('readers', 8, '--readers', 2, 4, 8)

    def fusion(self):
        folder = self.out / 'fusion'
        opts = [] if self.args.short else ['--length-627', '--runs', self.args.runs]
        env = self.env
        if self.args.dual:
            opts += ['--tp', 'experts', '--tp-threads', 8]
            env = dict(self.env, EDGE0_NUMA_PIN='1')
            self.note('本轮 fusion 固定双节点专家投影和词表切分，8 线程、32 槽')
        self.command([sys.executable, HERE/'fusion_ab.py', self.args.model, '--binary', self.bin/'edge0-infer',
                      '--out', folder, '--threads', 8, '--slots', 32 if self.args.dual else 64, *opts],
                     'fusion.log', env=env)
        if self.args.dry_run:
            return
        self.note('短测通过，输入、输出、完整 logits 和路由一致')
        self.hotspots(folder)
        if not self.args.short:
            path = folder / 'summary.json'
            data = json.loads(path.read_bytes())
            self.files.add(path)
            speed = data['median_tok_s']
            self.note(f"长测每组 {self.args.runs} 轮，中位数 off {speed['off']:.3f}，exact {speed['exact']:.3f} tok/s，"
                      f"精确融合 {data['exact_ms_per_token']:.2f} ms/步，目标 50 ms/步，"
                      f"账本峰值 {data['peak_ledger_bytes']} 字节")

    def perf(self):
        """Probe stat and sampling independently. Only monitor the child process."""
        if not self.args.dry_run and not shutil.which('perf'):
            self.note('跳过 perf，系统没有可执行的 perf')
            return
        env = dict(self.env, LC_ALL='C', PERF_BUILDID_DIR=str(self.out/'buildids'),
                   EDGE0_QWEN4_SLOT_TRANSFERS='1')
        probe = [sys.executable, '-S', '-c', 'sum(range(1000000))']
        for kind, events in [('stat', ['cycles:u,instructions:u,cache-references:u,cache-misses:u',
                                      'cycles:u,instructions:u', 'task-clock:u']),
                             ('record', ['cycles:u', 'cpu-clock:u'])]:
            def options(event, path):
                opts = ['-x', ',', '--no-big-num'] if kind == 'stat' else ['-F', '99']
                return ['perf', kind, *opts, '-e', event, '-o', path, '--']

            for index, event in enumerate(events):
                prefix = f'probe-{kind}-{index}'
                sample = self.out / (prefix + '.out')
                try:
                    self.command(options(event, sample) + probe, prefix + '.log', env=env, timeout=30)
                    if self.args.dry_run or (sample.stat().st_size and
                            (kind != 'stat' or b'<not ' not in sample.read_bytes())):
                        break
                except subprocess.CalledProcessError:
                    continue
            else:
                self.note(f'跳过 perf {kind}，事件或权限不可用，详见 probe-{kind}-*.log 和 .out')
                continue
            self.note(f'perf {kind} 使用 {event}，包含进程启动、预填和解码')
            for mode in ('off', 'exact'):
                name = f'perf-{kind}-{mode}'
                path = self.out / (name + ('.csv' if kind == 'stat' else '.data'))
                log = self.command(options(event, path) + self.infer('off'), name + '.log',
                                   env=dict(env, EDGE0_QWEN4_FUSION=mode), timeout=1200)
                if not self.args.dry_run:
                    validate_run(log)
                    if not path.stat().st_size:
                        raise ValueError(name + ' 采样为空')
                if kind == 'record':
                    report = self.command(['perf', 'report', '--stdio', '--sort', 'dso,symbol',
                                           '--percent-limit', '0.5', '-i', path], f'perf-report-{mode}.txt', env=env)
                    if not self.args.dry_run:
                        # Exclude perf headers, command lines, paths and other DSOs from the small archive.
                        hot = [s.strip() for s in report.read_text(encoding='utf8', errors='replace').splitlines()
                               if re.match(r'^\s*[0-9.]+%\s+edge0-infer\s+\[\.\]\s+', s)]
                        if hot:
                            text = self.out / f'perf-hot-{mode}.txt'
                            text.write_text('\n'.join(hot[:40]) + '\n', encoding='utf8')
                            self.files.add(text)
                        else:
                            self.note(f'{mode} 没有符合条件的程序热点，检查本地 perf-report-{mode}.txt')
                elif not self.args.dry_run:
                    if b'<not ' in path.read_bytes():
                        self.note(name + ' 有未计数事件，请检查 CSV')
                    self.files.add(path)

    def finish(self):
        report = self.out/'report.md'
        report.write_text('\n'.join(self.lines) + '\n', encoding='utf8')
        self.files.add(report)
        archive = self.out/'results.tar.gz'
        with tarfile.open(archive, 'x:gz') as tar:
            for path in sorted(self.files):
                if path.is_symlink() or not path.is_file():
                    continue
                info = tar.gettarinfo(str(path), arcname=path.relative_to(self.out).as_posix())
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                with path.open('rb') as src:
                    tar.addfile(info, src)
        print('中文报告', report, '\n本地统计包', archive, flush=True)

    def execute(self):
        if not self.args.dry_run:
            print('本轮目录', self.out, flush=True)
            if (ROOT/'COMMIT').exists():
                self.note('版本 ' + (ROOT/'COMMIT').read_text().strip())
            snapshot(self.out/'before.json')
            self.files.add(self.out/'before.json')
        failed = set()
        try:
            for i, stage in enumerate(self.args.stages, 1):
                print(f'[{i}/{len(self.args.stages)}] {stage}', flush=True)
                start = time.monotonic()
                if stage == 'tp' and 'dense' in failed:
                    self.note('跳过 tp，本轮 dense 数据不可用')
                    continue
                if stage == 'fusion' and self.args.dual and 'parallel' in failed:
                    self.note('跳过双节点专家长测，短测对照失败')
                    continue
                try:
                    getattr(self, stage)()
                except (OSError, ValueError, KeyError, IndexError, TypeError, csv.Error, subprocess.SubprocessError) as e:
                    failed.add(stage)
                    self.note(f'{stage} 失败，请查阅本地 errors.log 和相应日志')
                    if self.args.dry_run:
                        raise
                    with (self.out/'errors.log').open('a', encoding='utf8') as f:
                        print(stage, str(e), file=f)
                    print(str(e), file=sys.stderr, flush=True)
                else:
                    if not self.args.dry_run:
                        self.note(f'{stage} 结束，用时 {time.monotonic()-start:.1f} 秒')
        except KeyboardInterrupt:
            self.note('手动中断，保留已完成项目')
            return 130
        finally:
            if not self.args.dry_run:
                snapshot(self.out/'after.json')
                self.files.add(self.out/'after.json')
                self.finish()
        return int(bool(failed))


def main(argv=None):
    args = parse(argv)
    scratch = Path(os.environ.get('EDGE0_TMPDIR', '/storage/tmp'))
    if args.dry_run:
        return Suite(args, scratch/'edge0-n2.PREVIEW').execute()
    if not scratch.is_absolute() or not scratch.is_dir() or not os.access(scratch, os.W_OK):
        raise SystemExit(f'需要可写的绝对目录 {scratch}，可通过 EDGE0_TMPDIR 指定')
    if ('key' in args.stages or 'scale' in args.stages or
            ('dense' in args.stages and not args.dense_csv)) and not (args.model/'base.gguf').is_file():
        raise SystemExit(f'缺少 {args.model}/base.gguf，请用 --model 指定模型目录')
    if set(args.stages) & {'run', 'parallel', 'ops', 'tp', 'sweep', 'perf', 'fusion'}:
        for name in ('assets.tsv', 'base.gguf', 'ple.gguf'):
            if not (args.model/name).is_file():
                raise SystemExit(f'缺少 {args.model/name}，请用 --model 指定已组装的模型目录')
    os.umask(0o077)
    out = Path(tempfile.mkdtemp(prefix='edge0-n2.', dir=scratch))
    return Suite(args, out).execute()


if __name__ == '__main__':
    sys.exit(main())
