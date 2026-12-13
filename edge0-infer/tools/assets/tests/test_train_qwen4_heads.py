import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
import train_qwen4_heads as trainer
from format_gguf import F16, Reader


def trace(path, offset=0):
    with path.open('wb') as f:
        for layer in range(40):
            cut = layer % 4 + 1
            for start, end in [(0, cut), (cut, 5)]:
                f.write(struct.pack('<II', layer, end - start))
                x = np.ones((end - start, 2048), dtype='<f4')
                x[:, 0] = np.arange(start, end)
                f.write(x.tobytes())
                ids = offset + layer + np.arange(start, end)[:, None] * 2 + np.arange(8)
                f.write(ids.astype('<i4').tobytes())
    return trainer.Trace(path)


@pytest.mark.l1
@pytest.mark.parametrize('mode,shift', [('owner', 0), ('target', 1)])
def test_alignment(tmp_path, monkeypatch, mode, shift):
    monkeypatch.setattr(trainer, 'CHUNK', 2)
    args = SimpleNamespace(device='cpu', batch_size=2, previous_layer=mode)
    traces = [trace(tmp_path / 'a'), trace(tmp_path / 'b', 100)]
    batches = list(trainer.batches(traces, 6, args, False))
    x, labels, prev, current = [torch.cat(rows) for rows in zip(*batches)]
    t = torch.tensor([1, 2, 3] * 2)
    expected = torch.ones((6, 2048))
    expected[:, 0] = t.float()
    torch.testing.assert_close(x[:, :2048], expected / (expected.square().mean(1, keepdim=True) + 1e-6).sqrt())
    ids = (6 + 2 * t + torch.tensor([0] * 3 + [100] * 3))[:, None] + torch.arange(8)
    assert torch.equal(x[:, 2048:2304], trainer.multi_hot(ids))
    assert torch.equal(x[:, 2304:], trainer.multi_hot(ids - 2 + shift))
    assert torch.equal(labels, ids + 3)
    assert torch.equal(prev, ids - 1)
    assert torch.equal(current, ids + 1)


@pytest.mark.l1
def test_bad_trace(tmp_path):
    path = tmp_path / 'bad'
    source = trace(path)
    with path.open('r+b') as f:
        x, ids = source.offsets[6][0]
        f.seek(x)
        f.write(struct.pack('<f', float('nan')))
        f.seek(ids)
        f.write(struct.pack('<ii', 7, 7))
        with pytest.raises(ValueError, match='nonfinite'):
            source.rows(f, 6, 0, 1)
        with pytest.raises(ValueError, match='expert IDs'):
            source.rows(f, 6, 0, 1, ids=True)
        f.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match='incomplete block'):
        trainer.Trace(path)


@pytest.mark.l2
def test_export(tmp_path, monkeypatch, capsys):
    (tmp_path / 'assets.tsv').write_text('role\tbytes\tsha256\tfilename\nbase\t1\t' + 'a' * 64 + '\tbase.gguf\n')
    a, b = trace(tmp_path / 'a'), trace(tmp_path / 'b', 100)
    out = tmp_path / 'heads.gguf'
    argv = ['train', '--assets', str(tmp_path), '--epochs', '1', '--out', str(out),
            '--train', str(a.path), '--eval', str(a.path)]
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit, match='2'):
        trainer.main()
    argv[-1] = str(b.path)
    trainer.main()
    assert 'target_t-1=0.500000 target_t=0.750000' in capsys.readouterr().out
    reader = Reader(out)
    assert reader.metadata['prerouter.base_sha256'].data == 'a' * 64
    assert reader.metadata['prerouter.owners'].data == list(range(6, 39))
    assert len(reader.tensors) == 99
    for layer in range(6, 39):
        for part, dims in [('fc1', (2560, 512)), ('fc2', (512, 256)), ('linear_init', (2560, 256))]:
            name = f'blk.{layer}.prerouter_{part}.weight'
            assert reader.tensors[name].shape == dims and reader.tensors[name].type == F16
            assert np.isfinite(np.frombuffer(reader.data(name), '<f2')).all()
    out.unlink()
