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
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
NETWORK = Path(os.environ.get("FACET_FLY", HERE / "models" / "flyvis.npz"))

MODEL = 0
EXTENT = 15              # rings of columns around the central one
SIZE = 403               # canvas, in pixels, that the 721 columns cover
FIELD_DEG = 150.0        # degrees the canvas spans; the camera picture is stretched over it
BACKGROUND = 0.5
COLUMN_PX = 13           # receptor spacing and width in canvas pixels
MOTION = [f"{t}{d}" for t in ("T4", "T5") for d in "abcd"]
TAU_S = 0.020            # Giant Fiber membrane time constant
LPLC2_PER_SIDE = {"right": 102, "left": 108}   # FlyWire v783 annotations


class Network:
    """FlyVis after training is  v += dt / max(tau, dt) * (-v + bias + W relu(v) + light)  over 45,669 neurons,
    with 1.5 million connections in W: one sparse product a step, on the CPU. convert_fly.py writes the file."""

    def __init__(self, path=NETWORK):
        if not Path(path).exists():
            raise SystemExit(f"the fly's network is missing: {path} (see README, step 2)")
        with np.load(path) as z:
            n = len(z["bias"])
            self.matrix = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(n, n))
            self.bias, self.gain = z["bias"], z["gain"]
            self.steady = z["state"]                       # after half a second of uniform gray
            self.lit = np.flatnonzero(z["column"])         # the photoreceptors, and the column each belongs to
            self.column = z["column"][self.lit] - 1
            self.grid = z["grid"]                          # (8 T4/T5 subtypes, 721 columns) -> neuron
        self.voltage = self.steady.copy()

    def run(self, inputs):
        """Light on the ommatidia (steps, 721) in, voltages of T4/T5 (steps, 8, 721) out."""
        out = np.empty((len(inputs), *self.grid.shape), np.float32)
        for i, light in enumerate(inputs):
            drive = self.matrix @ np.maximum(self.voltage, 0)
            drive += self.bias
            drive[self.lit] += light[self.column]
            self.voltage += self.gain * (drive - self.voltage)
            out[i] = self.voltage[self.grid]
        return out


def columns():
    """Hexagonal coordinates (u, v) of the 721 columns, in FlyVis's order."""
    n = EXTENT
    return np.array([(u, v) for u in range(-n, n + 1) for v in range(max(-n, -n - u), min(n, n - u) + 1)])


def receptor_inputs(canvas):
    """What the 721 ommatidia receive from each frame (frames, 403, 403) in [0, 1]: the mean of a 13 x 13 pixel
    square around each column's centre, as FlyVis's BoxEye does."""
    u, v = columns().T
    row = np.trunc(COLUMN_PX * (u + v / 2)).astype(int) + SIZE // 2
    col = COLUMN_PX * v + SIZE // 2
    total = np.zeros((len(canvas), SIZE + 1, SIZE + 1))
    total[:, 1:, 1:] = canvas.cumsum(1, dtype=np.float64).cumsum(2)
    top, left, bottom, right = row - 6, col - 6, row + 7, col + 7
    area = total[:, bottom, right] - total[:, top, right] - total[:, bottom, left] + total[:, top, left]
    return (area / COLUMN_PX ** 2).astype(np.float32)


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
