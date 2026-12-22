"""Tests for the fly without its trained network: the eye and the network's equation on a small made-up one."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fly  # noqa: E402
import fly_stream  # noqa: E402


@pytest.fixture
def network(tmp_path):
    """8 x 721 neurons; the first 721 see the light, the next 721 receive twice the first ones' voltage."""
    n = 8 * 721
    w = fly.sp.csr_matrix((np.full(721, 2.0, np.float32), (np.arange(721, 1442), np.arange(721))), shape=(n, n))
    column = np.zeros(n, int)
    column[:721] = np.arange(1, 722)
    path = tmp_path / "flyvis.npz"
    np.savez(path, data=w.data, indices=w.indices, indptr=w.indptr, bias=np.full(n, 0.1, np.float32),
             gain=np.full(n, 0.5, np.float32), state=np.zeros(n, np.float32), column=column,
             grid=np.arange(n).reshape(8, 721))
    return path


def test_the_eye():
    canvas = np.zeros((2, fly.SIZE, fly.SIZE), np.float32)
    canvas[0, :, 208:] = 1                    # right part white
    canvas[1] = 0.5
    seen, xy = fly.receptor_inputs(canvas), fly.positions(fly.columns())
    assert seen.shape == (2, 721) and np.allclose(seen[1], 0.5)
    assert np.all(seen[0][xy[:, 0] > 1] == 1) and np.all(seen[0][xy[:, 0] < 1] == 0)


def test_the_equation(network):
    out = fly.Network(network).run(np.full((2, 721), 0.5, np.float32))
    assert np.allclose(out[:, 0], [[0.3], [0.45]])                       # 0.5 (0.1 + 0.5), then half way again
    assert np.allclose(out[:, 1], [[0.05], [0.025 + 0.05 + 0.3]])        # and 0.5 x 2 x 0.3 from the first


def test_missing_network(tmp_path):
    with pytest.raises(SystemExit, match="README"):
        fly.Network(tmp_path / "none.npz")


def test_a_stream_reports_every_step(network, monkeypatch):
    monkeypatch.setattr(fly.Network.__init__, "__defaults__", (network,))
    stream = fly_stream.Stream()
    for _ in range(3):
        trace = stream.push(np.random.default_rng(0).integers(0, 255, (3, 480, 480), np.uint8))
    assert len(trace) == len(stream.motion) == 5 and np.isfinite(trace).all()
    assert stream.flow.shape == (721, 2) and stream.subtypes.shape == (8,) and stream.cells.shape == (37,)
