"""统计单条回答内的重复窗口和连续循环。输入只包含回答，不包括提示词。"""
from collections import Counter
import json
import re
import unicodedata


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def windows(seq, n):
    total = len(seq) - n + 1
    if total <= 0:
        return 0, 0
    return total - len({seq[i:i+n] for i in range(total)}), total


def loops(seq, min_length=24, max_period=128):
    """Mark excess copies of runs with >=3 complete cycles. Count overlapping runs once."""
    n = len(seq)
    marked = bytearray(n)
    longest, period = 0, 0
    for p in range(1, min(max_period, n//3)+1):
        start = 0
        for stop in range(p, n+1):
            if stop < n and seq[stop] == seq[stop-p]:
                continue
            span = stop-start
            if span >= max(min_length, 3*p):
                # A partial trailing copy counts only after three complete copies.
                marked[start+p:stop] = b'\x01'*(span-p)
                if span > longest:
                    longest, period = span, p
            start = stop-p+1
    return sum(marked), longest, period


def metrics(text, ids=None):
    seq = normalize(text)
    if not seq:
        raise ValueError('没有可评估的可见文字')
    extra, span, period = loops(seq)
    result = dict(chars=len(seq), loop_chars=extra, loop_rate=extra/len(seq),
                  longest_loop=span, period=period, loop_hit=int(extra > 0))
    for k in (4,12,32):
        dup, total = windows(seq, k)
        result.update({f'dup{k}':dup, f'windows{k}':total, f'rep{k}':dup/total if total else None})
    sentences = Counter(s for s in map(normalize,re.split(r'[。！？!?；;\n]+',text)) if len(s)>=12)
    result.update(duplicate_sentences=sum(sentences.values())-len(sentences),
                  sentences=sum(sentences.values()))
    if ids is not None:
        count, total = windows(tuple(ids), 4)
        result.update(token_dup4=count,token_windows4=total,token_rep4=count/total if total else None)
    return result


def analyze_run(stdout, lines, budget):
    from tablet import fields
    data, = [json.loads(s) for s in lines if s.startswith('{') and '"generated_count"' in s]
    ids, = [json.loads(s.split(' ',1)[1]) for s in lines if s.startswith('GSQ_GENERATED ')]
    if (not data['input_complete'] or not data['state_valid'] or data['reused_tokens'] or
            not 0 < data['budget_peak'] <= budget or data['stop_reason'] not in ('length','end_of_generation') or
            data['generated_count']!=len(ids) or any(type(t)!=int or not 0<=t<data['vocabulary'] for t in ids)):
        raise ValueError('请求未完成、复用了缓存或生成编号不匹配')
    pre = fields(lines,'GSQ_PROFILE phase=prefill ')
    decode = fields(lines,'GSQ_PROFILE phase=decode ')
    t, d = float(pre['wall_s']), float(decode['wall_s'])
    if not t>0 or not d>=0:
        raise ValueError('计时无效')
    score = metrics(stdout.read_text(encoding='utf8'), ids[:-1] if data['tail_is_end'] else ids)
    return dict(input_tokens=data['input_count'], prefill_s=t, prefill_tok_s=data['input_count']/t,
                generated=len(ids), stop=data['stop_reason'], decode_s=d, decode_steps=int(decode['steps']),
                decode_tok_s=int(decode['steps'])/d if d else None, prefill_reads=int(pre['storage_read_bytes']),
                peak=data['budget_peak'], **score)


def prompt(bank, cases):
    from tablet_subset import subset
    data = ({k:(bank/k).read_text(encoding='utf8') for k in cases} if bank.is_dir() else subset(bank))
    marker = '<<<材料结束>>>'
    parts = []
    for j,key in enumerate(cases,1):
        body,sep,_ = data[key].partition(marker)
        if not sep or not body.strip():
            raise ValueError('缺少材料 '+key)
        parts.append(f'案例{j}\n{body}{marker}')
    task = ('这是两个独立项目。请写一份约700字的中文联合评审记录，分别分析每个项目的两项关键风险。'
            '每一项写清原文证据、证据的局限、验证方法及判定依据。最后给出两项应首先执行的行动。'
            '不要重复前文，不要混用两个项目的证据。')
    if len(parts)!=2:
        task = f'以上为{len(parts)}个项目。请分别指出各项材料中的关键风险、直接证据和下一步行动，限700字。不要混用材料。'
    return '\n\n'.join(parts)+'\n'+task


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('answers',nargs='+',type=Path)
    for path in p.parse_args().answers:
        print(json.dumps(dict(answer=path.name,**metrics(path.read_text(encoding='utf8'))),ensure_ascii=False))
