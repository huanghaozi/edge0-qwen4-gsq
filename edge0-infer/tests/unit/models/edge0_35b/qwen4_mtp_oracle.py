"""Compare an F16 or TQ2 standalone draft GGUF with the native three-position test."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tools.assets.format_gguf import Reader


def reference(path):
    reader = Reader(path)
    ts = reader.tensors
    raw = np.memmap(path, dtype='u1', mode='r')

    def w(name, select=None):
        key = name if name in ('output', 'token_embd') else 'blk.40.' + name
        t = ts[key + '.weight']
        start = reader.data_offset + t.offset
        data = raw[start:start+t.size].reshape(*t.shape[:0:-1], -1)
        if select is not None:
            data = data[select]
        if t.type in (0, 1):
            return data.view('<f4' if t.type == 0 else '<f2').astype('f', copy=False)
        if t.type == 30:
            return (data.view('<u2').astype('<u4') << 16).view('<f4')
        shape = (*data.shape[:-1], t.shape[0])
        if t.type == 8:
            blocks = data.reshape(-1, 34)
            return (blocks[:, :2].view('<f2').astype('f') * blocks[:, 2:].view('i1')).reshape(shape)
        if t.type == 35:
            blocks = data.reshape(-1, 66)
            packed = blocks[:, :64].reshape(-1, 2, 1, 32)
            shifts = np.arange(0, 8, 2, dtype='u1')[:, None]
            codes = ((packed >> shifts) & 3).reshape(-1, 256).astype('f') - 1
            return (codes * blocks[:, 64:].view('<f2')).reshape(shape)
        raise ValueError(f'unsupported draft oracle weight {key}: {t.type}')

    def mm(name, x, select=None):
        key = name if name == 'output' else 'blk.40.' + name
        kind = ts[key + '.weight'].type
        # CPU TQ2 dots against Q8_K activations, not the original F32 row.
        if kind == 35:
            rows = x.reshape(-1, 256)
            scale = np.abs(rows).max(axis=1, keepdims=True) / np.float32(127)
            x = (np.rint(rows / np.where(scale == 0, 1, scale)) * scale).reshape(x.shape)
        elif kind == 1:
            x = x.astype('f2').astype('f')
        return x @ w(name, select).T

    def norm(x, gamma):
        return x * (1 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6)) * gamma

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -80, 80)))

    def silu(x):
        return x * sigmoid(x)

    def mix(x, name, inject=True):
        y = norm(x, w(name + '_norm').reshape(4, 2048))
        lo = mm(name + ('_down_inject' if inject else '_down'), y.reshape(-1, 8192)) / 4
        gate = sigmoid(mm(name + '_up', silu(lo[:, :256]))).reshape(y.shape)
        return (y*gate).mean(axis=1), 2 * sigmoid(lo[:, 256:, None])

    def rotate(x, pos):
        angle = pos[:, None, None] * 1e7 ** (-np.arange(32, dtype=np.float32)/32)
        a, b = x[..., :32], x[..., 32:64]
        return np.concatenate((a*np.cos(angle)-b*np.sin(angle), b*np.cos(angle)+a*np.sin(angle), x[..., 64:]), axis=-1)

    ids = np.array([42, 55, 68]); pos = np.arange(len(ids), dtype=np.float32)
    hidden = (((np.arange(3*8192)*13)%127-63)/64).astype('f').reshape(3,8192); hidden[0] = 0
    e = norm(w('token_embd', ids), w('nextn.enorm'))
    h = norm(hidden, w('nextn.hnorm')).reshape(3,4,2048)
    x = mm('nextn.eh_proj', np.concatenate((np.broadcast_to(e[:, None, :], h.shape), h), axis=-1))
    a, inject = mix(x, 'hc_attn')
    qg = mm('attn_q', a[-1:]).reshape(1,16,512)
    q = rotate(norm(qg[:,:,:256], w('attn_q_norm')), pos[-1:])[0]
    k = rotate(norm(mm('attn_k', a).reshape(3,2,256), w('attn_k_norm')), pos)
    v = mm('attn_v', a).reshape(3,2,256)
    k, v = [np.repeat(z.astype('f2').astype('f'), 8, axis=1) for z in (k,v)]
    scores = np.einsum('hd,thd->ht', q, k)/16
    probs = np.exp(scores - scores.max(axis=1,keepdims=True)); probs /= probs.sum(axis=1,keepdims=True)
    o = mm('attn_output', (np.einsum('ht,thd->hd', probs, v) * sigmoid(qg[0,:,256:])).ravel())
    x = x[-1:] + o * inject[-1:]; f, inject = mix(x, 'hc_ffn'); f=f[0]
    router = w('ffn_gate_inp') @ f; top = np.argsort(-router)[:8]
    p = np.exp(router[top]-router[top].max()); p /= p.sum()
    o = np.zeros(2048, dtype='f')
    for i, prob in zip(top, p):
        o += prob * mm('ffn_down_exps', silu(mm('ffn_gate_exps', f, i)) * mm('ffn_up_exps', f, i), i)
    o += sigmoid(w('ffn_gate_inp_shexp') @ f) * mm('ffn_down_shexp', silu(mm('ffn_gate_shexp', f)) * mm('ffn_up_shexp', f))
    x += o * inject; head, _ = mix(x,'nextn.hc_head',False)
    logits = np.concatenate([mm('output', head[0], slice(i,i+2048)) for i in range(0,248320,2048)])
    return x.ravel(), logits


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('binary', type=Path); p.add_argument('gguf', type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / 'rows.bin'
        subprocess.run([args.binary.resolve(), args.gguf.name, dump], cwd=args.gguf.resolve().parent, check=True)
        hidden, logits = np.split(np.fromfile(dump, dtype='<f4'), [8192])
    ref_hidden, ref_logits = reference(args.gguf)
    for name, actual, ref in [('hidden',hidden,ref_hidden),('logits',logits,ref_logits)]:
        cosine = (actual @ ref) / (np.linalg.norm(actual)*np.linalg.norm(ref))
        rms = np.linalg.norm(actual-ref) / np.linalg.norm(ref)
        print(f'{name}: cosine={cosine:.8f} relative_l2={rms:.6f}')
        if not (cosine > .999 and rms < .045): raise SystemExit('draft row mismatch')
    print(f'draft token native={logits.argmax()} reference={ref_logits.argmax()}')
    if logits.argmax()!=ref_logits.argmax(): raise SystemExit('draft token mismatch')
