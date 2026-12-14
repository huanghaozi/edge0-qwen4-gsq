"""只用本地题库，保留三题材料，快速对照各题的一组子任务。"""
import json
from pathlib import Path

SYSTEM = '你是一名严谨的中文工程与质量领域专家，回答要具体、结构化、可执行。'
FOCUS = {
    'A001': '列出最优先的两个根因假设，用批次、设备数据支持并指出证据不足。给一个能区分两者的验证试验及判定标准。',
    'B001': '从物料和供应链中选两个具体风险。每行列出物料、失效后果、S/O/D、RPN、预防及探测措施。',
    'C001': '抽取8D第四节的炉温、气密、扭矩及各自的规范，判断是否合格。结合第三节，指出是否接受报告的根因及缺少什么证据。'
}


def subset(path):
    rows = {}
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f:
            r = json.loads(line)
            key = r['id']
            if key in FOCUS:
                body, sep, _ = r['prompt'].partition('<<<材料结束>>>')
                if not sep or key in rows:
                    raise ValueError('材料缺失或用例重复 '+key)
                rows[key] = body+sep+'\n\n仅回答以下子题，中文，限180字。\n'+FOCUS[key]
    if rows.keys() != FOCUS.keys():
        raise ValueError('缺少测试用例')
    return {k: rows[k] for k in FOCUS}


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    data = subset(a.bank)
    a.output.mkdir(mode=0o700)
    for key, prompt in data.items():
        (a.output/key).write_bytes(prompt.encode('utf8'))
