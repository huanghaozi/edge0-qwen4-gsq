"""平板 Qwen4 GSQ 近似解码。保留全量预填充，正式计时禁用诊断探针。"""
import argparse
from array import array
from collections import Counter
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

from tablet import ROOT, append_csv, cpu_list, environment, launch, measurements
from fusion_ab import profile_rows, report_627, window
from assets.format_gguf import Reader

ACTIONS = ('turbo', 'turbo-run', 'turbo-quality', 'turbo-profile', 'turbo-compare')
DEFAULT_USER = '你好，请用中文介绍一下你自己。'


def split_weights(cpus, spec):
    if spec == 'auto':
        return [10]*6+[21, 21] if cpus == list(range(8)) else [1]*len(cpus)
    if spec == 'equal':
        return [1]*len(cpus)
    values = list(map(int, spec.split(',')))
    if len(values) != len(cpus) or not all(1 <= x <= 1000 for x in values):
        raise ValueError('每个 CPU 需要一个 1 到 1000 的权重')
    return values


def decode(vocabulary, ids):
    # The GSQ GGUF tokenizer uses the GPT-2 byte alphabet.
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(n): n for n in plain}
    table.update({chr(256+i): n for i, n in enumerate(b for b in range(256) if b not in plain)})
    if not all(type(x) is int and 0 <= x < len(vocabulary) for x in ids):
        raise ValueError('词表索引越界')
    return bytes(table[c] for x in ids for c in vocabulary[x]).decode('utf8', 'replace')


def check_window(row, budget, top):
    ids, rate = window(row, budget)
    generated = ids[1]
    grams = Counter(tuple(generated[i:i+8]) for i in range(len(generated)-7))
    if len(set(generated)) < 20 or max(grams.values()) >= 4:
        raise ValueError('摘要存在明显循环，拒绝计入速度')
    a = row['weight_activity']['decode']
    if (a['demand'] != 110 * 40 * top or a['hits'] != a['demand'] or a['loads'] or a['bytes']
            or not math.isfinite(row['prefill_seconds']) or row['prefill_seconds'] <= 0):
        raise ValueError('专家次数、常驻命中或预填充时间异常')
    return ids, rate


def replay(tokens):
    prompt, generated = tokens['input'], tokens['generated']
    n = len(prompt)
    if n < 2 or len(generated) < 2 or n > 4096 or tokens['chunking'] != 'split-last':
        raise ValueError('质量对照要求 2~4096 个输入，至少两个输出，末尾单独预填充')
    blocks = [dict(start=0, length=n-1, phase='prefill', sample=False),
              dict(start=n-1, length=1, phase='prefill', sample=True)]
    blocks.extend(dict(start=n+i, length=1, phase='decode', sample=True) for i in range(len(generated)-1))
    return dict(tokens=prompt+generated[:-1], blocks=blocks)


def alignment(reference, forced, same_prefill=True):
    # Replay returns one logit row and greedy token per block, including
    # the non-sampled prompt prefix. Exclude BOTH prefill rows from scoring.
    if len(forced) != len(reference)+1 or (same_prefill and forced[1] != reference[0]):
        raise ValueError('回放位置或预填充首词不匹配')
    return sum(a == b for a, b in zip(reference[1:], forced[2:])), len(reference)-1


def quality_rows(reference, folder, same_prefill=True):
    forced = json.loads((folder / 'tokens.json').read_bytes())
    matched, total = alignment(reference, forced['generated'], same_prefill)
    width = 248320
    if forced['logits_shape'] != [total+2, width]:
        raise ValueError('回放 logits 形状不符')
    losses, masked = [], 0
    with (folder / 'logits.f32').open('rb') as f:
        f.seek(2 * width * 4)
        for target in reference[1:]:
            logits = array('f')
            logits.fromfile(f, width)
            if not all(map(math.isfinite, logits)):
                raise ValueError('出现非有限 logits')
            peak = max(logits)
            if logits[target] == -10000:
                masked += 1
                continue
            losses.append(peak-logits[target]+math.log(sum(math.exp(v-peak) for v in logits)))
    return dict(matched=matched, steps=total, agreement=matched/total, masked=masked,
                mean_nll_unmasked=statistics.mean(losses) if losses else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=ACTIONS)
    parser.add_argument('--model', type=Path, default=Path(os.getenv('MODEL', '/storage/models/gsq')))
    parser.add_argument('--binary', type=Path, default=Path(os.getenv('EDGE0_BIN_DIR', ROOT / 'bin'))/'edge0-infer')
    parser.add_argument('--cpus', default='0-7', help='默认使用平板的全部八核')
    parser.add_argument('--shares', default='auto', help='auto、equal 或按 CPU 升序用逗号分隔的矩阵行权重')
    parser.add_argument('--slots', type=int, default=96, help='每层候选专家和缓存槽数量')
    parser.add_argument('--top', type=int, default=4, help='单步每层实际执行的路由专家数')
    parser.add_argument('--vocab', choices=('zh', 'full'), default='zh')
    parser.add_argument('--parallel-ple', action='store_true', help='使用已有权重读取线程并行读 16 行')
    parser.add_argument('--budget', type=int, default=10_000_000_000)
    parser.add_argument('--user', default=DEFAULT_USER, help='直接推理和质量对照的提示词')
    parser.add_argument('--max-tokens', type=int, default=48)
    parser.add_argument('--runs', type=int, help='正式测速默认三轮')
    parser.add_argument('--pause', type=int, default=0, help='正式轮次间隔秒数')
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--perf', action='store_true', help='仅 turbo-profile 额外尝试 perf stat')
    parser.add_argument('--dry-run', action='store_true')
    a = parser.parse_args()
    bench = a.action in ('turbo', 'turbo-compare')
    if a.runs is None:
        a.runs = 3 if bench else 1
    try:
        cpus = cpu_list(a.cpus)
        weights = split_weights(cpus, a.shares)
    except ValueError as err:
        parser.error(str(err))
    if (not 8 <= a.slots <= 256 or not 1 <= a.top <= 8 or not 2 <= len(cpus) <= 256
            or not 0 < a.budget <= 16_000_000_000 or not 1 <= a.runs <= 100 or not 0 <= a.pause <= 3600
            or not 1 <= a.max_tokens <= 4096 or a.timeout < 1 or a.perf and a.action != 'turbo-profile'
            or not bench and (a.runs != 1 or a.pause) or a.action == 'turbo-quality' and not 2 <= a.max_tokens <= 128):
        parser.error('请检查槽数、专家数、CPU、预算、轮数、输出长度或测量模式')
    header = (f'近似解码，CPU {cpus}，行权重 {weights}，候选 {a.slots}/256，执行 {a.top}/8，'
              f'词表 {a.vocab}，并行 PLE {a.parallel_ple}，预算 {a.budget} 字节。')
    print(header, flush=True)
    if a.dry_run:
        print(a.action, f'627 输入 + 10 预热 + 100 计时，{a.runs} 轮，间隔 {a.pause} 秒' if bench else '诊断或直接推理')
        return
    scratch = Path(os.getenv('EDGE0_TMPDIR', '/var/tmp'))
    if not scratch.is_absolute() or not scratch.is_dir() or not os.access(scratch, os.W_OK):
        parser.error('请设置 EDGE0_TMPDIR 为可写绝对目录')
    if not (a.model/'assets.tsv').is_file() or not a.binary.is_file():
        parser.error('缺少模型或二进制，请检查 --model 与 --binary')
    if not set(cpus).issubset(os.sched_getaffinity(0)):
        parser.error('可用 CPU 数量不足，请显式传入 --cpus')
    os.umask(0o077)

    def env(equal=False, profile=False):
        settings = environment('fast', scratch, False, True, profile)
        values = [1]*len(cpus) if equal else weights
        settings.update(EDGE0_GSQ_WORKSPACE='1', EDGE0_GSQ_SHARES=','.join(map(str, values)),
                        EDGE0_GSQ_PLE=str(int(a.parallel_ple)))
        return settings

    def command(action='run', exact=False):
        opts = ['routing=actual', 'experts=slots', 'expert_slots='+str(a.slots), 'numa_split=off', 'tensor_parallel=off']
        if not exact:
            opts.extend(['prompt_experts='+str(a.slots), 'decode_experts='+str(a.top), 'decode_vocab='+a.vocab])
        return [str(a.binary.resolve()), action, '--model', str(a.model.resolve()), '--device', 'cpu',
                '--threads', str(len(cpus)), '--prefill-threads', str(len(cpus)), '--thinking', 'off',
                '--temperature', '0', '--presence-penalty', '0', '--memory-budget', str(a.budget),
                *[v for opt in opts for v in ('--model-option', opt)]]

    user_args = ['--user', a.user, '--max-tokens', str(a.max_tokens), '--verbose']
    if a.action == 'turbo-run':
        os.sched_setaffinity(0, cpus)
        cmd = command()+user_args
        os.execve(cmd[0], cmd, env())

    out = Path(tempfile.mkdtemp(prefix='edge0-turbo.', dir=scratch))
    print('结果目录', out, flush=True)

    def note(msg):
        print(msg, flush=True)
        with (out/'报告.md').open('a', encoding='utf8') as f:
            print(msg+'\n', file=f)

    def run(name, cmd, settings=None, routes=None):
        return launch(out, name, cmd, settings or env(), cpus, a.timeout, False, routes)

    note('# 平板单会话测试\n\n'+header)
    if bench:
        prompt = report_627(out)
        modes = ['equal', 'weighted'] if a.action == 'turbo-compare' else ['weighted']
        rates = {name: [] for name in modes}
        previous = None
        cases = [(i+1, name) for i in range(a.runs) for name in (reversed(modes) if i % 2 else modes)]
        for index, (rep, mode) in enumerate(cases):
            if index and a.pause:
                time.sleep(a.pause)
            name = f'{mode}-{rep}'
            cmd = command('bench')+['--user-file', str(prompt), '--show-ids', '--warmup', '10',
                                    '--ntok', '100', '--runs', '1']
            stdout, _ = run(name, cmd, env(equal=mode == 'equal'))
            rows = [json.loads(s) for s in stdout.read_bytes().splitlines() if s.startswith(b'{')]
            row, = [r for r in rows if r['type'] == 'run']
            ids, rate = check_window(row, a.budget, a.top)
            if previous is not None and ids != previous:
                raise ValueError('同一近似设置生成的输入或输出 ID 不一致')
            if previous is None:
                vocab = Reader(str(a.model/'base.gguf')).metadata['tokenizer.ggml.tokens'].data
                answer = decode(vocab, ids[1])
                del vocab
                print('本轮摘要片段\n'+answer, flush=True)
                (out/'answer.txt').write_text(answer, encoding='utf8')
            previous = ids
            rates[mode].append(rate)
            activity = row['weight_activity']['decode']
            append_csv(out/'bench.csv', dict(test=name, tok_s=rate, seconds=row['decode_seconds'],
                       prefill_s=row['prefill_seconds'], unique=len(set(ids[1])), hits=activity['hits'],
                       demand=activity['demand'], loads=activity['loads'], peak=row['memory_snapshot']['ledger']['peak_bytes']))
            note(f"{name} 预填充 {row['prefill_seconds']:.2f} 秒，计时 100 步 {rate:.4f} tok/s，"
                 f"平均 {1000/rate:.2f} 毫秒/步，专家命中 {activity['hits']}/{activity['demand']}。")
        for mode, values in rates.items():
            med = statistics.median(values)
            verdict = '不足三轮，仅供参考' if len(values) < 3 else (
                '中位数超过 10 tok/s' if med > 10 else '中位数未超过 10 tok/s')
            note(f'{mode} 中位数 {med:.4f}，范围 {min(values):.4f}~{max(values):.4f} tok/s，{verdict}。')
        note('请复核 answer.txt 的可读性和事实。速度只计单会话解码，不包含模型载入、预填充与预热。')
    elif a.action == 'turbo-profile':
        cmd = command()+['--user', DEFAULT_USER, '--max-tokens', '8', '--verbose', '--route-trace', str(out/'routes')]
        if a.perf:
            perf = shutil.which('perf')
            counters = 'task-clock,context-switches,page-faults'
            if perf and not subprocess.run([perf, 'stat', '-e', counters, '--', 'true'], capture_output=True).returncode:
                cmd = [perf, 'stat', '-o', str(out/'perf.txt'), '-e', counters, '--']+cmd
            else:
                note('perf 不可用，继续用内置计时。')
        _, lines = run('profile', cmd, env(profile=True), out/'routes')
        steps = [json.loads(s) for s in (out/'routes').read_bytes().splitlines()]
        if len(steps) != 7 or any(step['top_k'] != a.top or len(step['layers']) != 40 or
                any(layer['actual'] != layer['executed'] or len(set(layer['actual'])) != a.top
                    for layer in step['layers']) for step in steps):
            raise ValueError('实际执行路由与预期不一致')
        profile_rows(out, 'profile', lines)
        values = measurements(lines, True)
        append_csv(out/'sync.csv', values)
        for line in lines:
            if line.startswith('gsq-worker phase=decode '):
                worker = dict(s.split('=', 1) for s in line.split()[1:])
                index = int(worker['index'])
                append_csv(out/'workers.csv', dict(cpu_requested=cpus[index-1], **worker))
        note(f"带探针短测，图 {values['graph_execute_ms']} 毫秒/步，PLE {values['inputs_ple_ms']} 毫秒/步，"
             f"屏障占图线程 CPU 时间 {values['barrier_pct']}%。每个工作线程的累计毫秒见 workers.csv。")
    else:
        ref = out/'reference'
        stdout, _ = run('reference', command(exact=True)+user_args+['--out', str(ref)])
        tokens = json.loads((ref/'tokens.json').read_bytes())
        print('原始专家与词表\n'+stdout.read_text(encoding='utf-8', errors='replace'))
        path = out/'forced.json'
        path.write_text(json.dumps(replay(tokens)), encoding='utf8')
        run('forced', command()+['--replay', str(path), '--out', str(out/'forced')])
        stats = quality_rows(tokens['generated'], out/'forced')
        append_csv(out/'quality.csv', stats)
        note(f"按原始输出逐步回放，解码贪心首选一致 {stats['matched']}/{stats['steps']} "
             f"({stats['agreement']:.2%})，词表排除了 {stats['masked']} 个参考目标。该比例不代表任务准确率。")
        stdout, _ = run('free', command()+user_args)
        print('近似自由生成\n'+stdout.read_text(encoding='utf-8', errors='replace'))
    archive = out/'results.tar.gz'
    with tarfile.open(archive, 'w:gz') as pack:
        for name in ('报告.md', 'bench.csv', 'freq.csv', 'quality.csv', 'phases.csv', 'ops.csv',
                     'sync.csv', 'workers.csv', 'perf.txt'):
            if (out/name).is_file():
                pack.add(out/name, arcname=name)
    print('本地统计包', archive, flush=True)


if __name__ == '__main__':
    main()
