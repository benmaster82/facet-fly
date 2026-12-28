"""Records what the website replays: the model's activity while a dark disc approaches, passes or leaves.

    .venv\\Scripts\\python docs\\make_activity.py        # writes docs/activity.js; needs models/flyvis.npz

Nothing is drawn by hand: every value is a voltage of the simulation, minus its value at rest, divided by the largest
one of its layer over the three stimuli, in 15 steps. The file holds activity and which neurons are connected, for a few
hundred of the 1.5 million connections; it holds none of the network's weights.
"""
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fly  # noqa: E402
import fly_stream  # noqa: E402

FRAMES, START, LASTS = 45, 0.3, 0.9                    # at 30 per second; seconds of stillness, then of motion
FAR, NEAR, RADIUS = 1.0, 0.1, 0.045                    # distance of the disc, and its size at distance 1, in pictures
TYPES = {"R1": 0, "L1": 8, "L2": 9, "Mi1": 20, "Tm1": 43}        # place in FlyVis's list of cell types
CHAIN = [("R1", "L1"), ("R1", "L2"), ("L1", "Mi1"), ("L2", "Tm1"), ("Mi1", "T4"), ("Tm1", "T5")]
SHOWN = 70                                             # connections drawn for each pair


def disc(kind, t):
    """Centre x, y and radius, in parts of the picture."""
    s = float(np.clip((t - START) / LASTS, 0, 1))
    if kind == "pass":
        return -0.2 + 1.4 * s, 0.5, RADIUS / 0.35
    return 0.5, 0.5, RADIUS / (FAR + (NEAR - FAR) * (s if kind == "approach" else 1 - s))


def record(kind):
    y, x = np.mgrid[:480, :480] / 480
    stream, seen = fly_stream.Stream(50.0), []
    run = stream.network.run

    def spy(inputs):                                   # the same steps, one at a time, keeping every voltage
        out = []
        for light in inputs:
            out.append(run(light[None])[0])
            seen.append(stream.network.voltage.copy())
        return np.array(out)

    stream.network.run = spy
    trace, cells, look = [], [], fly.lplc2
    fly.lplc2 = lambda *a: cells.append(look(*a)[0]) or cells[-1][None]
    for k in range(0, FRAMES, 3):
        discs = [disc(kind, i / 30) for i in range(k, k + 3)]
        trace.append(stream.push(np.stack([np.uint8(140 - 110 * np.clip(480 * (r - np.hypot(x - a, y - b)) + 0.5, 0, 1)) for a, b, r in discs])))
    fly.lplc2 = look
    voltage = np.array(seen[-len(np.concatenate(trace)):])
    return stream, voltage - seen[24], np.concatenate(cells), np.concatenate(trace)       # 25 steps of adaptation first


def main():
    kinds, layers, traces = ("approach", "pass", "recede"), {}, {}
    for kind in kinds:
        stream, change, cells, trace = record(kind)
        grid, angles = stream.network.grid, np.radians(stream.preferred)
        own = {name: change[:, 721 * place:721 * (place + 1)] if place < 13 else None for name, place in TYPES.items()}
        first = grid[0, 0] - 35 * 721                  # Lawf1 and Lawf2 have fewer cells: from T4a, count back
        for name in ("Mi1", "Tm1"):
            own[name] = change[:, first + 721 * TYPES[name]:first + 721 * (TYPES[name] + 1)]
        for name, rows in (("T4", slice(0, 4)), ("T5", slice(4, 8))):
            up = np.maximum(change[:, grid[rows]], 0)
            own[name] = np.einsum("tsc,s->tc", up, np.exp(1j * angles[rows]))
        own["LPLC2"] = cells
        layers[kind], traces[kind] = own, trace
    order = [*TYPES, "T4", "T5", "LPLC2"]
    top = {n: max(np.abs(layers[k][n]).max() for k in kinds) for n in order}
    packed = {}
    for kind in kinds:
        out = []
        for n in order:
            v = layers[kind][n]
            code = np.rint(np.angle(v) / (2 * np.pi) * 16).astype(int) % 16 if np.iscomplexobj(v) else (v < 0).astype(int)
            out.append((np.rint(np.abs(v) / top[n] * 15).astype(int) << 4 | code).astype(np.uint8))
        packed[kind] = base64.b64encode(zlib.compress(np.concatenate(out, 1).tobytes(), 9)).decode()
    # a few of the real connections, drawn at random among those of each pair
    rng, matrix = np.random.default_rng(0), stream.network.matrix
    start = {n: ([721 * p] if p < 13 else [first + 721 * p]) for n, p in TYPES.items()} | {"T4": grid[:4, 0], "T5": grid[4:, 0]}
    wires = []
    for a, b in CHAIN:
        pairs = np.concatenate([np.argwhere(matrix[s:s + 721, start[a][0]:start[a][0] + 721].toarray() != 0) for s in start[b]])
        some = pairs[rng.permutation(len(pairs))[:SHOWN]]
        wires.append([a, b, some[:, ::-1].ravel().tolist()])
        print(a, "->", b, len(pairs), "connections in the model")
    xy = fly.positions(stream.uv)
    mid = fly.centres(stream.uv, 30.0, xy)
    near = [(c, i) for i, m in enumerate(mid) for c in rng.permutation(np.flatnonzero(np.hypot(*(xy - xy[m]).T) <= 30))[:4]]
    for n in ("T4", "T5"):
        some = [near[k] for k in rng.permutation(len(near))[:SHOWN]]
        wires.append([n, "LPLC2", np.array(some).ravel().tolist()])
    data = {"steps": len(trace), "layers": [[n, len(layers["pass"][n][0])] for n in order], "xy": np.round(xy / 75, 3).tolist(),
            "mid": mid.tolist(), "wires": wires, "gf": {k: np.round(v, 3).tolist() for k, v in traces.items()},
            "disc": {k: [[round(float(q), 3) for q in disc(k, i / 50)] for i in range(len(trace))] for k in kinds}, "activity": packed}
    (HERE / "activity.js").write_text("// made by make_activity.py from the simulation\nwindow.ACTIVITY = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print({k: round(float(v.max()), 2) for k, v in traces.items()}, "size", (HERE / "activity.js").stat().st_size)


if __name__ == "__main__":
    main()
