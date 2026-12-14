"""平板单会话测速和 GGML 屏障诊断。仅使用 Python 标准库。"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tarfile
import tempfile
import time

from fusion_ab import audit, profile_rows, report_627, window


ROOT = Path(__file__).resolve().parents[2]
SWITCHES = ('SMALL_OPS', 'FAST_ID', 'MATVEC')
PLANS = {'check': ['base', 'fast'], 'ops': ['base', 'chain', 'expert', 'fast', 'park'],
         'sweep': ['base', 'fast'], 'bench': ['base', 'fast'], 'perf': ['base', 'fast'],
         'detail': ['base', 'fast'], 'compare': ['base', 'fast'], 'run': ['fast']}


def cpu_list(spec):
    cores = []
    for item in spec.split(','):
        ends = [int(v) for v in item.split('-')]
        if len(ends) > 2 or not 0 <= ends[0] <= ends[-1] < 1024:
            raise ValueError('CPU 编号范围无效')
        cores.extend(range(ends[0], ends[-1] + 1))
    if len(set(cores)) != len(cores):
        raise ValueError('CPU 编号重复')
    return sorted(cores)


def environment(label, scratch, dual, pin, profile):
    # Avoid inheriting a different routing, special kernel or profiling mode.
    env = {k: v for k, v in os.environ.items() if not k.startswith('EDGE0_')}
    env.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch),
               EDGE0_TMPDIR=str(scratch), EDGE0_MAP_COLD=str(int(not dual)),
               EDGE0_GSQ_PROFILE='3' if profile else '0',
               EDGE0_GGML_POLL='1', EDGE0_QWEN4_FUSION='exact',
               EDGE0_QWEN4_SLOT_TRANSFERS='1', EDGE0_NUMA_PIN=str(int(pin and dual)),
               EDGE0_GSQ_PIN=str(int(pin and not dual)), EDGE0_GSQ_WAIT='4096' if label == 'park' else '0',
               EDGE0_GSQ_NEON=str(int(not dual and label in ('fast', 'park'))))
    if label == 'legacy':
        env.update(EDGE0_QWEN4_FUSION='off', EDGE0_QWEN4_SLOT_TRANSFERS='0', EDGE0_NUMA_PIN='0')
        env.pop('EDGE0_GGML_POLL')
    level = {'legacy': 0, 'base': 0, 'chain': 1, 'expert': 2, 'fast': 3, 'park': 3}[label]
    for i, key in enumerate(SWITCHES):
        env['EDGE0_GSQ_' + key] = str(int(i < level))
    return env


def fields(lines, prefix):
    row, = [dict(pair.split('=', 1) for pair in line.split()[1:]) for line in lines if line.startswith(prefix)]
    return row


def measurements(lines, fast):
    p = fields(lines, 'GSQ_PROFILE phase=decode ')
    s = fields(lines, 'gsq-sync phase=decode ')
    steps = int(p['steps'])
    cpu, wait = float(s['worker_cpu_ms']), float(s['barrier_cpu_ms'])
    if (steps != 7 or int(p['segments']) != steps * 81 or not 0 <= wait <= cpu or
            not math.isfinite(cpu) or cpu <= 0 or (fast and any(int(s[k]) <= 0 for k in ('fast_id', 'saved', 'matvec')))):
        raise ValueError('短测计数、线程 CPU 时间或优化命中数异常')
    row = dict(steps=steps, barrier_pct=round(100 * wait / cpu, 2),
               read_MB=round(int(p['storage_read_bytes']) / 1e6, 3))
    row.update({k: float(v) for k, v in s.items() if k != 'phase'})
    for k in ('wall', 'graph_execute', 'expert_load', 'inputs_ple', 'other_forward'):
        row[k + '_ms'] = round(1000 * float(p[k + '_s']) / steps, 3)
    return row


def append_csv(path, row):
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)


def read_number(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return -1


def launch(out, name, command, env, cpus, timeout, dual, routes=None):
    stdout, log = out / (name + '.stdout'), out / (name + '.stderr')
    policies = sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy[0-9]*'))
    samples = []
    print('运行', name, flush=True)
    start = time.monotonic()
    bind = None if dual else lambda: os.sched_setaffinity(0, cpus)
    with stdout.open('xb') as dest, log.open('xb') as err, subprocess.Popen(
            command, env=env, stdout=dest, stderr=err, preexec_fn=bind) as proc:
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed > timeout:
                    raise TimeoutError(f'{name} 超时，详见 {log}')
                # A route is flushed at the end of a forward. -1 marks untraced runs.
                step = -1
                if routes and routes.exists():
                    step = routes.read_bytes().count(b'\n')
                for policy in policies:
                    samples.append(dict(test=name, elapsed_s=round(elapsed, 3), completed_steps=step,
                                        policy=policy.name, current_kHz=read_number(policy / 'scaling_cur_freq'),
                                        limit_kHz=read_number(policy / 'scaling_max_freq')))
                try:
                    proc.wait(timeout=.25 if routes else 1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            proc.kill()
            raise
    for sample in samples:
        append_csv(out / 'freq.csv', sample)
    lines = log.read_text(encoding='utf8', errors='replace').splitlines()
    if proc.returncode:
        raise RuntimeError(f'{name} 退出码 {proc.returncode}，详见 {log}')
    if dual and not any('NUMA: selected nodes' in s and 'strict)' in s for s in lines):
        raise RuntimeError('未检测到严格双节点，拒绝记录')
    return stdout, lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=PLANS, default='check', nargs='?', help='短测、逐项、线程扫描、长测或 perf')
    p.add_argument('--model', type=Path, default=Path(os.getenv('MODEL', '/storage/models/gsq')))
    p.add_argument('--binary', type=Path, default=Path(os.getenv('EDGE0_BIN_DIR', ROOT / 'bin')) / 'edge0-infer')
    p.add_argument('--cpus', help='平板单组 CPU 列表，例如 0-5，线程数自动匹配')
    p.add_argument('--numa', action='store_true', help='严格双 NUMA，默认每节点 16 线程')
    p.add_argument('--threads', type=int, help='自动选择前 N 个可用核，双节点为每节点线程数')
    p.add_argument('--no-pin', action='store_true', help='仅限制进程可用核，关闭线程逐核绑定')
    p.add_argument('--slots', type=int, default=32)
    p.add_argument('--user', default='你好，请用中文介绍一下你自己。', help='仅 run 使用的提示词')
    p.add_argument('--max-tokens', type=int, default=32, help='仅 run 使用的生成上限')
    p.add_argument('--budget', type=int, default=10_000_000_000)
    p.add_argument('--runs', type=int, help='bench 和 compare 默认三轮，其余模式默认一轮')
    p.add_argument('--timeout', type=int, default=1800, help='单个进程超时秒数')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.runs is None:
        a.runs = 3 if a.action in ('bench', 'compare') else 1
    long_run = a.action in ('bench', 'compare', 'detail')
    modes = (['legacy'] if a.numa and a.action == 'check' else []) + PLANS[a.action]
    if (not 8 <= a.slots <= 256 or not 1 <= a.runs <= 100 or a.timeout < 1 or a.max_tokens < 1 or
            not 0 < a.budget <= 16_000_000_000 or a.threads is not None and not 1 <= a.threads <= 256 or
            a.cpus and (a.threads or a.numa or a.action == 'sweep') or a.action == 'sweep' and a.threads):
        p.error('请检查线程、CPU 列表、预算、槽数、轮数与超时参数')
    if a.dry_run:
        print('双节点' if a.numa else '单节点', a.action, ' → '.join(modes),
              '直接推理' if a.action == 'run' else '每组校验 8 个输出和完整 logits')
        if long_run:
            print(f'关闭屏障采样，627 输入 + 10 热身 + 100 步，重复 {a.runs} 轮')
        return
    scratch = Path(os.getenv('EDGE0_TMPDIR', '/storage/tmp' if a.numa else '/var/tmp'))
    if not scratch.is_absolute() or not scratch.is_dir() or not os.access(scratch, os.W_OK):
        p.error('请用 EDGE0_TMPDIR 指定可写的绝对目录')
    if not (a.model / 'assets.tsv').is_file() or not a.binary.is_file():
        p.error('找不到模型或二进制文件，请检查 --model 与 --binary')
    allowed = sorted(os.sched_getaffinity(0))
    if a.numa:
        groups = [(n, None) for n in ([8, 16] if a.action == 'sweep' else [a.threads or 16])]
    elif a.action == 'sweep':
        groups = [(n, allowed[:n]) for n in (2, 4, 6, 8) if n <= len(allowed)]
    else:
        cpus = cpu_list(a.cpus) if a.cpus else allowed[:a.threads or 6]
        if len(cpus) != (a.threads or len(cpus)) or not set(cpus).issubset(allowed):
            p.error('所选 CPU 超出当前进程允许范围')
        groups = [(len(cpus), cpus)]
    if not groups or any(not 2 <= n <= 256 for n, _ in groups):
        p.error('屏障对照需要 2 到 256 个线程')
    os.umask(0o077)
    def model_args(threads):
        return ['--model', str(a.model.resolve()), '--device', 'cpu', '--threads', str(threads),
                '--prefill-threads', str(threads), '--memory-budget', str(a.budget),
                '--thinking', 'off', '--temperature', '0', '--presence-penalty', '0',
                '--model-option', 'routing=actual', '--model-option', 'experts=slots',
                '--model-option', 'expert_slots=' + str(a.slots), '--model-option', 'tensor_parallel=off',
                '--model-option', 'numa_split=' + ('auto' if a.numa else 'off')]

    if a.action == 'run':
        threads, cpus = groups[0]
        if cpus:
            os.sched_setaffinity(0, cpus)
        cmd = [str(a.binary.resolve()), 'run'] + model_args(threads) + [
            '--user', a.user, '--max-tokens', str(a.max_tokens), '--verbose']
        os.execve(cmd[0], cmd, environment('fast', scratch, a.numa, not a.no_pin, False))
    out = Path(tempfile.mkdtemp(prefix='edge0-sync.', dir=scratch))
    print('结果目录', out, flush=True)
    report = out / '报告.md'

    def note(msg):
        print(msg, flush=True)
        with report.open('a', encoding='utf8') as f:
            print(msg + '\n', file=f)

    target = 20 if a.numa else 10
    note(f'# 单会话解码诊断（目标 {target} tok/s）')
    pin = '关闭' if a.no_pin else '开启（legacy 例外）'
    note(f'每层 {a.slots} 个专家槽，逐核绑定请求{pin}。短测带计时探针，屏障占比按所有参与图执行的线程 CPU 时间计算。')
    note('各阶段单位为毫秒/步。读盘量是整个短测解码阶段的合计。freq.csv 中频率单位为 kHz，-1 表示无读数。')
    prompt = out / 'question.txt'
    prompt.write_text('你好，请用中文介绍一下你自己。', encoding='utf8')
    check = None
    perf = None
    if a.action == 'perf':
        perf = shutil.which('perf')
        if not perf or subprocess.run([perf, 'stat', '-e', 'task-clock,context-switches,page-faults', '--', 'true'],
                                      capture_output=True).returncode:
            note('系统未提供可用的 perf 计数权限，继续使用内置屏障统计。')
            perf = None
    for threads, cpus in groups:
        note(f'## {threads} 线程，CPU {cpus if cpus else "按 NUMA 分配"}')
        common = model_args(threads)
        for rep in range(1 if long_run else a.runs):
            for mode in (reversed(modes) if rep % 2 else modes):
                name = f't{threads}-{rep+1}-{mode}'
                routes, result = out / (name + '.routes'), out / name
                cmd = [str(a.binary.resolve()), 'run'] + common + ['--user-file', str(prompt), '--max-tokens', '8',
                      '--verbose', '--route-trace', str(routes), '--out', str(result)]
                if perf:
                    cmd = [perf, 'stat', '-o', str(out / (name + '.perf')), '-e', 'task-clock,context-switches,page-faults', '--'] + cmd
                env = environment(mode, scratch, a.numa, not a.no_pin, True)
                _, lines = launch(out, name, cmd, env, cpus, a.timeout, a.numa, routes)
                current = audit(result, routes, a.budget)
                if check is not None and current != check:
                    raise ValueError(f'{name} 输入、输出、路由或 logits 不一致，停止测速')
                check = current
                if profile_rows(out, name, lines) != (0 if mode == 'legacy' else 7 * 241):
                    raise ValueError('精确融合计数不符')
                row = measurements(lines, mode in ('fast', 'park'))
                append_csv(out / 'sync.csv', dict(test=name, **row))
                note(f"{name} 图 {row['graph_execute_ms']}，专家载入 {row['expert_load_ms']}，整步 {row['wall_ms']}，"
                     f"屏障 CPU 占 {row['barrier_pct']}%，读盘 {row['read_MB']} MB。")
    note('所有短测通过，输入、输出、完整 logits 与 40 层实际路由一致。')
    if long_run:
        prompt = report_627(out)
        schedule = ['base', 'fast'] if a.action == 'compare' else ['fast']
        reference, rates = None, {m: [] for m in schedule}
        trials = [(i, m) for i in range(a.runs) for m in (reversed(schedule) if i % 2 else schedule)]
        for i, mode in trials:
            name = f'{a.action}-{i+1}-{mode}'
            env = environment(mode, scratch, a.numa, not a.no_pin, False)
            cmd = [str(a.binary.resolve()), 'bench'] + common + ['--user-file', str(prompt), '--warmup', '10',
                                                               '--ntok', '100', '--runs', '1', '--show-ids']
            if a.action == 'detail':
                cmd += ['--breakdown']
            stdout, _ = launch(out, name, cmd, env, cpus, a.timeout, a.numa)
            rows = [json.loads(line) for line in stdout.read_bytes().splitlines() if line.startswith(b'{')]
            row, = [r for r in rows if r['type'] == 'run']
            ids, rate = window(row, a.budget)
            if reference is not None and reference != ids:
                raise ValueError('正式轮次之间输入或输出 ID 不一致')
            reference = ids
            rates[mode].append(rate)
            activity = row['weight_activity']['decode']
            append_csv(out / 'bench.csv', dict(test=name, seconds=row['decode_seconds'], tok_s=rate,
                       hit_rate=activity['hit_rate'], expert_bytes=activity['bytes'],
                       request_read_bytes=row.get('request_storage_read_bytes')))
            note(f"{name} 计时 100 步 {rate:.4f} tok/s，平均 {1000/rate:.2f} 毫秒/步。含预热的专家命中率 {activity['hit_rate']:.2%}。")
            if a.action == 'detail':
                for key, item in row['breakdown']['fields'].items():
                    if key.endswith('_seconds'):
                        append_csv(out / 'detail.csv', dict(test=name, field=key, **item))
                        note(f"{key} 中位数 {1000*item['median']:.3f} 毫秒，P95 {1000*item['p95']:.3f} 毫秒。")
        for mode, values in rates.items():
            verdict = '分项诊断，仅作参考' if a.action == 'detail' else '不足三轮，仅作参考' if len(values) < 3 else (
                '达到目标' if statistics.median(values) >= target else '未达目标')
            note(f'{mode} 中位数 {statistics.median(values):.4f} tok/s，{verdict}。')
    archive = out / 'results.tar.gz'
    with tarfile.open(archive, 'w:gz') as pack:
        for name in ('报告.md', 'phases.csv', 'ops.csv', 'freq.csv', 'sync.csv', 'bench.csv', 'detail.csv'):
            if (out / name).is_file():
                pack.add(out / name, arcname=name)
    print('本地统计包', archive, flush=True)


if __name__ == '__main__':
    main()
