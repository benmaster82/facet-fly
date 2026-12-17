"""The fly: FlyVis model 0, our LPLC2 population and the Giant Fiber.

FlyVis (Lappalainen et al., Nature 2024) simulates the fly's optic lobe, 65
cell types in 721 columns, with connections from the connectome. It stops at
T4/T5, the motion detectors. LPLC2 and the Giant Fiber are our construction on
top of it:

  LPLC2   Klapoetke et al., Nature 2017: four dendritic arms, one per lobula
          plate layer, each extending along its layer's preferred direction.
          Outward motion along an arm excites it, inward motion inhibits it;
          the cell responds only when all four arms are driven together.
  GF      the escape neuron. Every LPLC2 contacts it with the mean number of
          synapses an LPLC2 makes onto the Giant Fiber of its side in FlyWire
          v783 (data/lplc2-to-gf.csv); its membrane integrates with 20 ms time
          constant. LC4, its second visual input, is not modelled.

Model 0 is the one of FlyVis's 50 whose eight T4/T5 subtypes are all
direction selective with T4 and T5 agreeing (data/lplc2-calibration.npz holds
the preferred direction and selectivity of every subtype, measured with moving
edges). It is also the best of the 50 on validation.
"""
import csv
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

import torch  # noqa: E402
import flyvis  # noqa: E402
from flyvis.datasets.rendering.eye import BoxEye  # noqa: E402

MODEL = 0
SIZE = 403               # BoxEye(extent=15, kernel_size=13) minimum frame size
FIELD_DEG = 150.0        # degrees the canvas spans; the camera picture is stretched over it
BACKGROUND = 0.5
COLUMN_PX = 13           # BoxEye kernel size: receptor spacing in canvas pixels
MOTION = [f"{t}{d}" for t in ("T4", "T5") for d in "abcd"]
TAU_S = 0.020            # Giant Fiber membrane time constant
LPLC2_PER_SIDE = {"right": 102, "left": 108}   # FlyWire v783 annotations


def load(index=MODEL):
    view = flyvis.NetworkView(f"flow/0000/{index:03d}", best_checkpoint_fn=lambda path, **kw: path / "best_chkpt")
    return view.init_network().eval()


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


def receptor_inputs(movies):
    """What the 721 ommatidia receive from each movie (frames, canvas, canvas) in [0, 1]."""
    eye = BoxEye(extent=15, kernel_size=13)
    with torch.no_grad():
        return torch.cat([eye(torch.as_tensor(m[None])) for m in movies])


def positions(uv):
    """Position in degrees (x right, y up) of each column, as BoxEye samples the canvas."""
    u, v = uv[:, 0].astype(float), uv[:, 1].astype(float)
    row, col = COLUMN_PX * (u + v / 2), COLUMN_PX * v
    return np.stack([col, -row], axis=1) * FIELD_DEG / SIZE


def centres(uv, radius_deg, xy, stride=3):
    """LPLC2 receptive field centres on a coarser hexagonal lattice tiling the eye, keeping only cells whose
    whole receptive field lies on the eye: at the border an arm would be cut short."""
    on_grid = (uv[:, 0] % stride == 0) & (uv[:, 1] % stride == 0)
    count = np.array([(np.hypot(*(xy - p).T) <= radius_deg).sum() for p in xy])
    return np.flatnonzero(on_grid & (count >= count.max()))


def lplc2(lattice, uv, preferred, weight, radius_deg=30.0, inhibition=1.0):
    """Responses (stimuli, frames, cells) of the LPLC2 population built on T4/T5 activity `lattice`
    (stimuli, frames, 8 subtypes, columns). Each arm sums its subtype's activity above the first frame in the
    columns it extends into, minus the same on the opposite side; the cell is the geometric mean of its arms."""
    xy = positions(uv)
    motion = np.maximum(lattice.astype(np.float32) - lattice[:, :1].astype(np.float32), 0)
    motion *= np.asarray(weight, dtype=np.float32)[:, None]
    pref = np.stack([np.cos(np.radians(preferred)), np.sin(np.radians(preferred))], axis=1)
    out = []
    for c in centres(uv, radius_deg, xy):
        offset = xy - xy[c]
        dist = np.hypot(*offset.T)
        inside = (dist > 0) & (dist <= radius_deg)
        cos = (pref @ offset[inside].T) / dist[inside]
        drive = motion[..., inside]
        signed = (drive * (np.maximum(cos, 0) - inhibition * np.maximum(-cos, 0))).sum(-1)
        arms = np.maximum(signed[..., :4] + signed[..., 4:], 0) / inside.sum()   # T4 + T5 of each layer
        out.append(np.exp(np.log(arms + 1e-9).mean(-1)))
    return np.stack(out, -1)


def weights(cal, index, silent=0.05):
    """How much each T4/T5 subtype counts in the arms: divided by its strongest edge response (FlyVis
    voltages differ in scale between cell types), times its direction selectivity; near-silent ones count 0."""
    peak = cal["tuning"][index].max(-1)
    floor = silent * peak.max()
    return np.where(peak > floor, cal["selectivity"][index] / np.maximum(peak, floor), 0.0)


def synapses_per_lplc2():
    """Mean LPLC2 synapses onto the Giant Fiber of the same side, counting unconnected cells."""
    per_side = {}
    with open(HERE / "data" / "lplc2-to-gf.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["gf_side"] == row["lplc2_side"]:
                per_side[row["gf_side"]] = per_side.get(row["gf_side"], 0) + int(row["synapses"])
    return float(np.mean([per_side[s] / LPLC2_PER_SIDE[s] for s in per_side]))
