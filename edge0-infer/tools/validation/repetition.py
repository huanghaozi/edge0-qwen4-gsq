"""统计单条回答内的重复窗口和连续循环。输入只包含回答，不包括提示词。"""
from collections import Counter
import csv
from difflib import SequenceMatcher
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


def sentences(text):
    """Keep the original sentences and Markdown roles for human review."""
    section = label = ''
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith('#'):
            section = line.lstrip('# ').strip('*')
            label = ''
            continue
        line = re.sub(r'^[-+•]\s+|^\d+[.、)]\s*', '', line)
        line = line.replace('**', '').strip()
        field = re.match(r'^([^。！？；：:]{2,10})[：:]\s*',line)
        if field:
            label, line = field.group(1),line[field.end():]
        elif line and not raw.startswith(' '):
            label = ''
        for s in re.findall(r'[^。！？!?]+[。！？!?]*',line):
            if len(normalize(s)) >= 6:
                yield section, label, s.strip()


def review(text, path):
    """Flag candidate pairs. A repeated template may still convey new facts."""
    parts = list(sentences(text))
    seen = []
    candidates = 0
    def display(s):
        return "'"+s if s.startswith(('=','+','-','@')) else s
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['序号','章节','栏目','原句','优先对照序号','提示','人工结论','说明'])
        for i,(section,label,body) in enumerate(parts,1):
            v = normalize(body)
            keys = re.findall(r'结合|判定|依据|表明|说明|显示|可能|不足|无法|未能|未提供|尚未|不能|缺少|需要|要求|导致|是否|存在|确认|建议|因此|若|则|同时|但是|应当|必须',v)
            best, other, note = 0., '', ''
            for j,(old,markers) in enumerate(seen,1):
                same = SequenceMatcher(None,old,v,autojunk=False)
                common = same.find_longest_match().size
                score = same.ratio()
                flags=[]
                if old[:4]==v[:4]:
                    flags.append('相同开头')
                if common>=8 or score>=.50:
                    flags.append(f'最长公共片段{common}字')
                if len(keys)>=2 and len(markers)>=2:
                    m=SequenceMatcher(None,markers,keys,autojunk=False).find_longest_match()
                    if m.size>=2:
                        flags.append('相似框架 '+'…'.join(keys[m.b:m.b+m.size]))
                if flags and score+len(flags)/4 > best:
                    best, other, note = score+len(flags)/4,j,'；'.join(flags)
            seen.append((v,keys))
            candidates+=int(bool(note))
            writer.writerow([i,display(section),display(label),display(body),other,note,'',''])
    return dict(body_sentences=len(parts),review_candidates=candidates)


def reviewed(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows or any(row['序号']!=str(i) or row['人工结论'] not in ('复读','非复读','截断')
                       for i,row in enumerate(rows,1)):
        raise ValueError('请按顺序保留全部原句并完成逐句标注。只有高度相近且信息增量很小才标为复读。')
    n=sum(row['人工结论']!='截断' for row in rows)
    if not n:
        raise ValueError('没有可复核的完整句')
    repeated=[int(row['序号']) for row in rows if row['人工结论']=='复读']
    return dict(完整句=n,复读句号=repeated,复读句数=len(repeated),复读率=len(repeated)/n)


def analyze_run(stdout, lines, budget):
    from tablet import fields
    data, = [json.loads(s) for s in lines if s.startswith('{') and '"generated_count"' in s]
    ids, = [json.loads(s.split(' ',1)[1]) for s in lines if s.startswith('GSQ_GENERATED ')]
    if (not data['input_complete'] or not data['state_valid'] or data['reused_tokens'] or
            not 0 < data['budget_peak'] <= budget or data['stop_reason'] not in ('length','end_of_generation','capacity') or
            data['tail_is_end'] != (data['stop_reason']=='end_of_generation') or
            data['generated_count']+int(data['tail_is_end'])!=len(ids) or
            any(type(t)!=int or not 0<=t<data['vocabulary'] for t in ids)):
        raise ValueError('请求未完成、复用了缓存或生成编号不匹配')
    pre = fields(lines,'GSQ_PROFILE phase=prefill ')
    decode = fields(lines,'GSQ_PROFILE phase=decode ')
    t, d = float(pre['wall_s']), float(decode['wall_s'])
    if not t>0 or not d>=0:
        raise ValueError('计时无效')
    score = metrics(stdout.read_text(encoding='utf8'), ids[:-1] if data['tail_is_end'] else ids)
    return dict(input_tokens=data['input_count'], prefill_s=t, prefill_tok_s=data['input_count']/t,
                generated=data['generated_count'], stop=data['stop_reason'], decode_s=d, decode_steps=int(decode['steps']),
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
    p.add_argument('--reviewed',action='store_true',help='汇总逐句人工复核后的 review.csv')
    args=p.parse_args()
    for path in args.answers:
        stats=reviewed(path) if args.reviewed else metrics(path.read_text(encoding='utf8'))
        print(json.dumps(dict(answer=path.name,**stats),ensure_ascii=False))
