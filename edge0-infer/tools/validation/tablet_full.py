"""平板单会话。默认每层执行 8 个专家，--rapid 开启近似解码。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from tablet import ROOT, append_csv, cpu_list, environment, fields, launch
from fusion_ab import audit, profile_rows, report_627, window
from tablet_turbo import DEFAULT_USER, decode, quality_rows, replay, split_weights
from tablet_subset import FOCUS, SYSTEM, subset
import repetition
from assets.format_gguf import Reader


RAPID_COUNTS = [4 if i < 3 or i == 39 else 2 if i <= 34 and i % 2 == 0 else 3 for i in range(40)]


def weights(cpus, spec):
    if spec == 'auto' and cpus == list(range(8)):
        return [10]*6+[24, 24]
    return split_weights(cpus, spec)


def options(model, binary, count, budget, action='run'):
    opts = ('experts=resident', 'numa_split=off', 'tensor_parallel=off', 'routing=actual')
    return [str(binary.resolve()), action, '--model', str(model.resolve()), '--device', 'cpu',
            '--threads', str(count), '--prefill-threads', str(count), '--memory-budget', str(budget),
            *[v for opt in opts for v in ('--model-option', opt)], '--thinking', 'off',
            '--temperature', '0', '--presence-penalty', '0']


def settings(scratch, shares, profile=False, plan=True, hint=True):
    env = environment('fast', scratch, False, True, profile)
    env.update(EDGE0_MAP_EXPERTS='1', EDGE0_GSQ_WORKSPACE='1', EDGE0_GSQ_SHARES=','.join(map(str, shares)),
               EDGE0_GSQ_ROUTE_IO=str(int(hint)), EDGE0_GSQ_PLAN=str(int(plan)))
    return env


def checked(row, budget):
    ids, rate = window(row, budget)
    tokens = ids[1]
    if len(set(tokens)) < 20 or max(Counter(tuple(tokens[i:i+8]) for i in range(len(tokens)-7)).values()) >= 4:
        raise ValueError('检测到重复输出，不能计入速度')
    if any(type(x) != int or not 0 <= x < 248320 for x in tokens):
        raise ValueError('输出越界')
    return ids, rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['full', 'full-run', 'full-check', 'full-profile', 'full-quality', 'full-bank', 'full-long'])
    p.add_argument('--model', type=Path, default=Path(os.getenv('MODEL', '/storage/models/gsq')))
    p.add_argument('--reference', type=Path, help='原始 F16 模型目录，用于同前缀或题库对照')
    p.add_argument('--binary', type=Path, default=Path(os.getenv('EDGE0_BIN_DIR', ROOT/'bin'))/'edge0-infer')
    p.add_argument('--cpus', default='0-7')
    p.add_argument('--shares', default='auto')
    p.add_argument('--w4', action='store_true', help='只在单步解码使用 W4 稠密矩阵，需先运行 pack-w4')
    p.add_argument('--rapid', action='store_true', help='启用 W4、每层执行 2~4 个专家、Q8 路由与近似词表投影')
    p.add_argument('--no-screen', action='store_true', help='关闭 rapid 的词表粗筛，全维投影')
    p.add_argument('--f32-router', action='store_true', help='关闭 rapid 的路由量化')
    p.add_argument('--no-delta', action='store_true', help='关闭 W4 的原位递归状态更新，改用原始实现')
    p.add_argument('--w4-file', type=Path, help='自定义 W4 文件，隐含 --w4')
    p.add_argument('--w4-prime', type=int, default=23, help='8 核时第 6、7 核的 W4 份额，其他核各 10')
    p.add_argument('--cases', nargs='+', choices=list(FOCUS), help='选择题目，full-long 默认合并 A001、B001')
    p.add_argument('--prompt-file', type=Path, help='full-long 使用自己的 UTF-8 输入文件')
    p.add_argument('--no-panel', action='store_true', help='恢复逐列预填充和原始卷积拼接')
    p.add_argument('--op-profile', action='store_true', help='full-long 记录算子时间')
    p.add_argument('--context', type=int, help='总上下文长度，full-long 默认 8192')
    p.add_argument('--no-plan', action='store_true')
    p.add_argument('--no-hint', action='store_true')
    p.add_argument('--perf', action='store_true')
    p.add_argument('--user', default=DEFAULT_USER)
    p.add_argument('--max-tokens', type=int, default=None)
    p.add_argument('--budget', type=int, default=16_000_000_000)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--bank', type=Path, help='本地 JSONL 题库或由 tablet_subset.py 导出的目录')
    a = p.parse_args()
    long_run = a.action=='full-long'
    if a.max_tokens is None:
        a.max_tokens = 768 if long_run else 48
    if long_run and a.context is None:
        a.context = 8192
    if a.context is not None and (a.context < 4096 or a.action not in ('full-run','full-long')):
        p.error('--context 适用于 full-run 和 full-long，最小为 4096')
    if long_run and (bool(a.prompt_file)==bool(a.bank) or a.prompt_file and a.cases):
        p.error('full-long 需指定 --prompt-file 或 --bank，只有题库可指定 --cases')
    if not long_run and (a.prompt_file or a.op_profile):
        p.error('--prompt-file 和 --op-profile 仅适用于 full-long')
    try:
        cpus = cpu_list(a.cpus)
        shares = weights(cpus, a.shares)
    except ValueError as exc:
        p.error(str(exc))
    if (not 2 <= len(cpus) <= 256 or not 1 <= a.runs <= 100 or not 1 <= a.max_tokens <= 4096 or
            not 1 <= a.w4_prime <= 100 or a.cases and a.action not in ('full-bank','full-long') or
            a.timeout < 1 or a.budget <= 0 or a.perf and a.action != 'full-profile' or
            a.action == 'full-quality' and not 2 <= a.max_tokens <= 128 or
            a.no_plan and a.action in ('full-check', 'full-profile')):
        p.error('请检查参数范围与模式')
    if (a.no_screen or a.f32_router) and not a.rapid:
        p.error('--no-screen 和 --f32-router 需要 --rapid')
    route = '每层选 8 执行 2~4' if a.rapid else '每层执行 8/256'
    head = '先算 512 维再精排' if a.rapid and not a.no_screen else '全维投影'
    router = 'Q8' if a.rapid and not a.f32_router else 'F32'
    mode = f'词表 248320，{head}，{router} 路由，{route}'
    print(f'{a.action} {mode}，CPU {cpus}，权重 {shares}，'
          f'复用图 {not a.no_plan}，预读 {not a.no_hint}。', flush=True)
    if a.action == 'full':
        print(f'627 输入、10 步预热、100 步计时，{a.runs} 轮。', flush=True)
    packed = None
    if a.w4 or a.w4_file or a.rapid:
        model = a.model.resolve()
        packed = (a.w4_file or model.with_name(model.name+'-dense.w4')).resolve()
        print(f'候选单步解码使用 W4，文件 {packed}，大核份额 {a.w4_prime}。预填充和专家保持原格式。',flush=True)
        if not a.dry_run and not packed.is_file():
            p.error('未找到 W4 文件，请先在相同模型目录运行 pack-w4')
    panel = not a.no_panel and (packed is not None or long_run)
    print(f'批量预填充 {panel}。', flush=True)
    if long_run:
        print(f'总上下文 {a.context}，自然生成最多 {a.max_tokens} 个 token，算子计时 {a.op_profile}。', flush=True)
    if a.dry_run:
        return
    scratch = Path(os.environ.get('EDGE0_TMPDIR', '/var/tmp'))
    if not scratch.is_absolute() or not scratch.is_dir() or not os.access(scratch, os.W_OK):
        p.error('请设置 EDGE0_TMPDIR 为可写绝对目录')
    if not set(cpus).issubset(os.sched_getaffinity(0)) or not a.binary.is_file():
        p.error('请检查 CPU 列表和可执行文件')
    os.umask(0o077)
    compare = a.action in ('full-bank', 'full-quality')
    if compare and (not a.reference or not (a.reference/'base.gguf').samefile(a.model/'base.gguf')):
        p.error('对照要求 --reference 指向与当前模型共用同一主权重文件的原版目录')
    if compare and next(iter(Reader(a.reference/'ple.gguf').tensors.values())).type != 1:
        p.error('参考 PLE 必须为 F16')
    print('PLE', {1:'F16', 8:'Q8_0'}[next(iter(Reader(a.model/'ple.gguf').tensors.values())).type], flush=True)

    def command(action='run', reference=False):
        cmd = options(a.reference if reference else a.model, a.binary, len(cpus), a.budget, action)
        if a.context is not None:
            cmd += ['--context',str(a.context)]
        return cmd

    def env(plan=True, profile=False, reference=False):
        e = settings(scratch, shares, profile, plan and not a.no_plan, not a.no_hint)
        if panel and not reference:
            e['EDGE0_GSQ_PANEL'] = '1'
        if a.op_profile:
            e['EDGE0_GSQ_PROFILE'] = '1'
        if packed and not reference:
            e.update(EDGE0_W4_DENSE=str(packed), EDGE0_W4_PRIME=str(a.w4_prime),
                     EDGE0_W4_INPLACE=str(int(not a.no_delta)), EDGE0_W4_RAPID=str(int(a.rapid)),
                     EDGE0_W4_SCREEN=str(int(a.rapid and not a.no_screen)),
                     EDGE0_W4_ROUTER_Q8=str(int(a.rapid and not a.f32_router)))
        return e

    user = ['--user', a.user, '--max-tokens', str(a.max_tokens), '--verbose']
    if a.action == 'full-run':
        os.sched_setaffinity(0, cpus)
        cmd = command()+user
        os.execve(cmd[0], cmd, env())

    out = Path(tempfile.mkdtemp(prefix='edge0-full.', dir=scratch))
    print('本地结果目录', out, flush=True)

    def note(msg):
        print(msg, flush=True)
        with (out/'报告.md').open('a', encoding='utf8') as f:
            print(msg+'\n', file=f)

    def run(name, cmd, plan=True, profile=False, routes=None, reference=False):
        return launch(out, name, cmd, env(plan, profile, reference), cpus, a.timeout, False, routes)

    if packed:
        note(f'候选使用 W4，{mode}，原位更新 {not a.no_delta}，文件 {packed}，大核份额 {a.w4_prime}。对照禁用 W4。')

    if long_run:
        prompt = (a.prompt_file.read_text(encoding='utf-8-sig') if a.prompt_file
                  else repetition.prompt(a.bank,a.cases or ['A001','B001']))
        if not prompt.strip():
            p.error('长文输入为空')
        path = out/'input.txt'
        path.write_bytes(prompt.encode('utf8'))
        cmd = command()+['--user-file',str(path),'--system',SYSTEM,'--max-tokens',str(a.max_tokens),
                         '--verbose','--show-ids']
        stdout, lines = run('long',cmd)
        stats = repetition.analyze_run(stdout,lines,a.budget)
        stats.update(repetition.review(stdout.read_text(encoding='utf8'),out/'review.csv'))
        append_csv(out/'long.csv',dict(context=a.context,panel=int(panel),rapid=int(a.rapid),profile=int(a.op_profile),**stats))
        if a.op_profile:
            profile_rows(out,'long',lines)
        (out/'answer.txt').write_bytes(stdout.read_bytes())
        note(f"输入 {stats['input_tokens']}，预填充 {stats['prefill_s']:.3f} 秒，"
             f"{stats['prefill_tok_s']:.2f} tok/s。生成 {stats['generated']}，结束原因 {stats['stop']}。")
        def ratio(k):
            return '样本过短' if stats[k] is None else f'{stats[k]:.3%}'
        note(f"重复 12 字窗口 {ratio('rep12')}，重复 4 词元窗口 {ratio('token_rep4')}，"
             f"连续循环占比 {ratio('loop_rate')}，最长循环 {stats['longest_loop']} 字。")
        note(f"正文 {stats['body_sentences']} 句，提示复核 {stats['review_candidates']} 句。"
             '请逐句复核 review.csv 和原文。只有高度相近且几乎不增加信息才计入复读。候选数不能直接当作复读率。')
        if stats['stop'] in ('length','capacity'):
            why = '总上下文' if stats['stop']=='capacity' else '输出'
            note(f'触及{why}上限，需检查答案是否写完，无法观察上限之后的行为。')
    elif a.action == 'full':
        cmd = command('bench')+['--user-file', str(report_627(out)), '--show-ids',
                                '--warmup', '10', '--ntok', '100', '--runs', '1']
        rates, previous = [], None
        for i in range(a.runs):
            stdout, _ = run(f'bench-{i+1}', cmd)
            rows = [json.loads(s) for s in stdout.read_bytes().splitlines() if s.startswith(b'{')]
            row, = [r for r in rows if r['type'] == 'run']
            ids, rate = checked(row, a.budget)
            if previous is not None and ids != previous:
                raise ValueError('各轮输入或生成 ID 不同')
            if previous is None:
                vocab = Reader(a.model/'base.gguf').metadata['tokenizer.ggml.tokens'].data
                answer = decode(vocab, ids[1])
                del vocab
                (out/'answer.txt').write_text(answer, encoding='utf8')
                print(answer, flush=True)
            previous = ids
            rates.append(rate)
            append_csv(out/'bench.csv', dict(run=i+1, tok_s=rate, prefill_s=row['prefill_seconds'],
                       decode_s=row['decode_seconds'], read_bytes=row.get('request_storage_read_bytes')))
            note(f"第 {i+1} 轮预填充 {row['prefill_seconds']:.2f} 秒，解码 {rate:.4f} tok/s，{1000/rate:.2f} 毫秒/步。")
        note(f'解码中位数 {statistics.median(rates):.4f} tok/s，范围 {min(rates):.4f}~{max(rates):.4f}。'
             + ('不足三轮，仅供参考。' if len(rates)<3 else '请一并检查 answer.txt。'))
    elif a.action in ('full-check', 'full-profile'):
        previous = None
        profile = a.action == 'full-profile'
        for plan in ([True] if profile else [False, True]):
            name = 'profile' if profile else ('cached' if plan else 'segmented')
            folder, routes = out/name, out/(name+'.routes')
            cmd = command()+['--user', DEFAULT_USER, '--max-tokens', '8', '--verbose',
                             '--out', str(folder), '--route-trace', str(routes)]
            if a.perf:
                perf = shutil.which('perf')
                counters = 'task-clock,context-switches,page-faults'
                if perf and not subprocess.run([perf, 'stat', '-e', counters, '--', 'true'], capture_output=True).returncode:
                    cmd = [perf, 'stat', '-o', str(out/'perf.txt'), '-e', counters, '--']+cmd
                else:
                    note('系统 perf 不可用，继续内置分析。')
            _, lines = run(name, cmd, plan, profile, routes)
            audit_row = audit(folder, routes, a.budget, RAPID_COUNTS if a.rapid else None)
            status = json.loads((folder/'result.json').read_bytes())
            if status['decode_plan_reuses'] != (6 if plan else 0):
                raise ValueError('执行图复用次数不符')
            if previous is not None and audit_row != previous:
                raise ValueError('词元、完整 logits 或路由不一致')
            previous = audit_row
            note(f"{name} 图复用 {status['decode_plan_reuses']} 次，完整 logits SHA256 {audit_row[1]}。")
            if profile:
                profile_rows(out, name, lines)
                for line in lines:
                    if line.startswith('gsq-worker phase=decode '):
                        entry = dict(pair.split('=',1) for pair in line.split()[1:])
                        append_csv(out/'workers.csv', dict(cpu=cpus[int(entry['index'])-1], **entry))
                s = fields(lines, 'gsq-sync phase=decode ')
                share = float(s['barrier_cpu_ms'])/float(s['worker_cpu_ms'])
                append_csv(out/'sync.csv', dict(barrier_share=share, **s))
                note(f'图内线程 CPU 时间中屏障占 {share:.2%}。探针会影响速度，请另跑 full。')
        if not profile:
            note('分段执行与复用图的 8 组全词表 logits、词元和解码路由逐项相同。')
    elif a.action == 'full-quality':
        ref, forced = out/'reference', out/'forced'
        run('reference', command(reference=True)+user+['--out', str(ref)], False, reference=True)
        tokens = json.loads((ref/'tokens.json').read_bytes())
        path = out/'forced.json'
        path.write_text(json.dumps(replay(tokens)), encoding='utf8')
        run('forced', command()+['--replay', str(path), '--out', str(forced)])
        stats = quality_rows(tokens['generated'], forced, same_prefill=False)
        stats['first_equal'] = json.loads((forced/'tokens.json').read_bytes())['generated'][1] == tokens['generated'][0]
        if stats['masked']:
            raise ValueError('检测到词表遮罩')
        append_csv(out/'quality.csv', stats)
        note(f"预填充首选相同 {stats['first_equal']}，相同前缀下解码首选一致 "
             f"{stats['matched']}/{stats['steps']} ({stats['agreement']:.2%})。任务得分另测。")
        run('free', command()+user)
    elif a.action == 'full-bank':
        if not a.bank:
            p.error('需要本地 --bank 路径')
        prompts = ({k:(a.bank/k).read_text(encoding='utf8') for k in (a.cases or FOCUS)}
                   if a.bank.is_dir() else subset(a.bank))
        for key, content in prompts.items():
            if a.cases and key not in a.cases:
                continue
            path = out/(key+'.txt')
            path.write_text(content, encoding='utf8')
            for label, ref in [('reference', True), ('candidate', False)]:
                name = key+'-'+label
                cmd = command(reference=ref)+['--user-file', str(path), '--system', SYSTEM,
                                             '--max-tokens', '320', '--verbose']
                stdout, lines = run(name, cmd, not ref, reference=ref)
                if not stdout.read_bytes().strip():
                    raise ValueError('模型未生成有效文本')
                for phase in ('prefill', 'decode'):
                    v = fields(lines, 'GSQ_PROFILE phase='+phase+' ')
                    append_csv(out/'bank.csv', dict(test=name, **v))
                note(f"{name} 解码 {v['steps']} 步，{int(v['steps'])/float(v['wall_s']):.3f} tok/s。")
        note('按中文指南的子题量表复核两组 .stdout，注意题目与输出只在本机保存。')


if __name__ == '__main__':
    main()
