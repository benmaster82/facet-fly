"""FlyVis's trained network 0 as one sparse matrix, models/flyvis.npz: the only step that needs PyTorch.

    python -m venv .cache\\convert
    .cache\\convert\\Scripts\\python -m pip install -r requirements-convert.txt
    .cache\\convert\\Scripts\\flyvis download-pretrained --skip_large_files     (with FLYVIS_ROOT_DIR, see README)
    .cache\\convert\\Scripts\\python convert_fly.py

Afterwards .cache can be deleted. FlyVis states no license for its pretrained networks, and flyvis.npz holds one:
do not publish it.
"""
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("FLYVIS_ROOT_DIR", str(HERE / ".cache" / "flyvis"))

import h5py  # noqa: E402
import datamate.directory  # noqa: E402


def _write_h5(path, val):
    # datamate 1.0.0 opens a new file, fails to find its dataset and deletes it while still open, which
    # Windows refuses: the first run, when FlyVis builds the connectome cache, crashed. Write it plainly.
    val = np.asarray(val)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, libver="latest", mode="w") as f:
        f["data"] = val


datamate.directory._write_h5 = _write_h5

import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
import flyvis  # noqa: E402
from flyvis.utils.nn_utils import simulation  # noqa: E402

import fly  # noqa: E402

DT = 0.02                # facet simulates at 50 Hz


def lattice_nodes(connectome, cell_types):
    """Every column's node for each of `cell_types`, ordered by (u, v), and those coordinates."""
    types = connectome.nodes.type[:].astype(str)
    u, v = connectome.nodes.u[:], connectome.nodes.v[:]
    nodes = []
    for name in cell_types:
        idx = np.flatnonzero(types == name)
        nodes.append(idx[np.lexsort((v[idx], u[idx]))])
    nodes = np.stack(nodes)
    return nodes, np.stack([u[nodes[0]], v[nodes[0]]], axis=1)


def main(out=fly.NETWORK):
    view = flyvis.NetworkView(f"flow/0000/{fly.MODEL:03d}", best_checkpoint_fn=lambda path, **kw: path / "best_chkpt")
    net = view.init_network().eval()
    grid, uv = lattice_nodes(net.connectome, fly.MOTION)
    if not np.array_equal(uv, fly.columns()):
        raise SystemExit("FlyVis orders its columns differently from fly.columns()")
    device = next(net.parameters()).device
    with torch.no_grad():
        state = net.steady_state(0.5, DT, 1).nodes.activity[0].cpu().numpy()
        with simulation(net):
            net.clamp()
            params = net._param_api()
            net.stimulus.zero(1, 1)
            net.stimulus.add_input(torch.arange(1, 722, dtype=torch.float32, device=device)[None, None, None])
            column = net.stimulus()[0, 0].cpu().numpy().round().astype(int)    # which ommatidium lights each neuron
        weight, bias, tau = (p.cpu().numpy() for p in (params.edges.weight, params.nodes.bias, params.nodes.time_const))
    n = len(bias)
    edges = net._target_indices.cpu().numpy(), net._source_indices.cpu().numpy()
    matrix = sp.csr_matrix((weight, edges), shape=(n, n), dtype=np.float32)
    matrix.sum_duplicates()
    cal = np.load(HERE / "data" / "lplc2-calibration.npz")
    row = list(cal["models"]).index(fly.MODEL)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, data=matrix.data, indices=matrix.indices, indptr=matrix.indptr, bias=bias,
                        gain=(DT / np.maximum(tau, DT)).astype(np.float32), state=state, column=column, grid=grid,
                        preferred=cal["preferred"][row], weight=fly.weights(cal, row))   # the last two for fly-corridor
    print(f"{out}: {n} neurons, {matrix.nnz} connections")


if __name__ == "__main__":
    main()
