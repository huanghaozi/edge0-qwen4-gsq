"""只输出计数。精确重复片段和低新增信息候选分列，二者都不能代替人工语义判断。"""
import re,unicodedata
from collections import defaultdict,deque
from difflib import SequenceMatcher
WORD=re.compile(r'[a-zA-Z]+(?:_[a-zA-Z0-9]+)*|\d+(?:\.\d+)?|[\u3400-\u9fff]|\S')
SPECIAL=re.compile(r'(?:\d+(?:\.\d+)?|[=+<>/*±×÷−-]|\b(?:not|no|never|false|true|increase|decrease|less|greater|higher|lower|incorrect|correct|possible|impossible)\b|[不无非未否增减升降])',re.I)
def coverage(text,width=128):
    """在该位置之前出现过相同且不重叠的 128 字符片段。对覆盖的字符区间取并集。"""
    first={};count=end=longest=0;start=0
    for i in range(len(text)-width+1):
        v=text[i:i+width];k=hash(v);j=first.setdefault(k,i)
        if i-j<width or text[j:j+width]!=v:continue
        if i>end:start=i
        count+=i+width-max(i,end)
        end=i+width
        longest=max(longest,end-start)
    return count,longest
def sentences(text):
    # 保留数字、否定、运算符和变量。不尝试从代码块判定句义。
    seq=re.sub(r'(?s)\x60\x60\x60.*?(?:\x60\x60\x60|$)','\n',text)
    for sent in re.split(r'(?<=[。！？!?])|(?<=\.)\s+|\n+',seq):
        words=tuple(WORD.findall(sent))
        if 12<=len(words)<=200:yield words
def low_change(text):
    index=defaultdict(lambda:deque(maxlen=8))
    total=dup=similar=0
    for w in sentences(text):
        total+=1
        # 保留实词的变化。核心信息变化时直接排除。剩余近似只能作为候选。
        key=tuple(SPECIAL.findall(' '.join(w)))
        prev=index[key]
        for old in reversed(prev):
            if old==w:
                dup+=1;break
        else:
            oldset=set(w)
            for old in reversed(prev):
                if abs(len(old)-len(w))>2 or (oldset-set(old)) or (set(old)-oldset):continue
                if SequenceMatcher(None,old,w,autojunk=False).ratio()>=.94:
                    similar+=1;break
        prev.append(w)
    return total,dup,similar
def scan(text):
    s=re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text)).strip()
    count,longest=coverage(s)
    n,dup,similar=low_change(unicodedata.normalize('NFKC',text))
    return dict(chars=len(s),duplicate_chars=count,longest_covered=longest,sentences=n,exact=dup,near=similar)
def summary(rows):
    lines=['','## 重复片段检查','',
           '按已有记录统计。思考和最终回答分开。未记录的文本和空回答不进入覆盖率分母。相同的数学表达式、引文和代码也可能重复，因此下列指标只用于筛查。','',
           '| 项目 | 模式 | 阶段 | 非空份数 | 128 字符重复覆盖 | 完整重句 / 参评句 | 高相似候选 |',
           '|---|---|---|---:|---:|---:|---:|']
    groups=defaultdict(list)
    for r in rows:
        for key,label in [('reason_stats','思考'),('answer_stats','回答')]:
            v=r.get(key)
            if v and v['chars']:groups[r['task'],r['mode'],label].append(v)
    for (task,mode,label),lst in sorted(groups.items()):
        def total(k):return sum(r[k] for r in lst)
        covered=100*total('duplicate_chars')/total('chars')
        lines.append(f"| {task} | {mode} | {label} | {len(lst)} | {covered:.2f}% | {total('exact')} / {total('sentences')} | {total('near')} |")
    return lines if groups else []
def test():
    s=''.join(chr(0x4e00+i) for i in range(200))
    assert coverage(s)==(0,0)
    assert coverage(s+s+s)==(400,400)
    assert coverage(s[:127]*2)==(0,0)
    x='Consider all integer solutions that have both indices positive and their sum exactly equal to 120.'
    assert low_change(x+'\n'+x)==(2,1,0)
    for other in (x.replace('120','121'),x.replace('positive','negative'),x.replace('equal','not equal')):
        assert low_change(x+'\n'+other)==(2,0,0)
    assert low_change(x+'\n'+x.replace('both','both both'))==(2,0,1)
    assert scan('')['duplicate_chars']==0
    assert not summary([])
if __name__=='__main__':
    test();print('重复检测正反例通过')
