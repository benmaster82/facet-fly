"""The fly watching a live stream, chunk by chunk; facet.py runs it as a child process.

A Stream keeps the network state between chunks, so frames can arrive from a
webcam as they are captured. Camera frames (square, grayscale 0-255) are
resized to the 403 x 403 canvas the eye samples, each brought to the same mean
brightness (the webcam's automatic exposure would otherwise flash), and
repeated up to the 50 Hz simulation rate.

    python fly_stream.py --serve          # what facet.py starts
    python fly_stream.py clip.npy         # speed and Giant Fiber on a recorded clip (frames, side, side) uint8

Protocol of --serve: chunks of 3 gray 480 x 480 frames on stdin. On stdout,
once, "layout {json}" (column positions in degrees, LPLC2 centres, T4/T5
subtypes and their preferred directions) and "ready"; then per chunk a line of
Giant Fiber values (one per 20 ms step), "motion ..." (mean T4/T5 activity per
step), "flow ..." (each column's motion vector, x and y interleaved),
"subtypes ..." (the 8 T4/T5 subtypes) and "lplc2 ..." (the 37 cells).
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image

import fly
from flyvis.utils.nn_utils import simulation


class Stream:
    def __init__(self, fps=50.0, camera_fps=30.0):
        self.fps, self.camera_fps = fps, camera_fps
        cal = np.load(fly.HERE / "data" / "lplc2-calibration.npz")
        row = list(cal["models"]).index(fly.MODEL)
        self.network = fly.load(fly.MODEL)
        self.grid, self.uv = fly.lattice_nodes(self.network.connectome, fly.MOTION)
        self.keep = torch.as_tensor(self.grid.ravel())
        self.preferred, self.weight = cal["preferred"][row], fly.weights(cal, row)
        self.synapses = fly.synapses_per_lplc2()
        self.params = None
        self.state = None
        self.gf = 0.0          # Giant Fiber membrane, carried across chunks
        self.rest = None       # T4/T5 running average, for the live view
        self.clock = 0.0       # camera time already simulated

    def _canvas(self, frames):
        canvas = np.stack([np.asarray(Image.fromarray(f).resize((fly.SIZE, fly.SIZE)), np.float32) / 255
                           for f in frames])
        # Undo the webcam's automatic exposure: every frame gets the gray background's mean.
        return np.clip(canvas * fly.BACKGROUND / canvas.mean((1, 2), keepdims=True).clip(0.02), 0, 1)

    def _upsample(self, frames):
        """Repeat camera frames so that each lasts 1 / camera_fps at the simulation rate."""
        end = self.clock + len(frames) / self.camera_fps
        steps = np.arange(int(round(self.clock * self.fps)), int(round(end * self.fps)))
        index = np.minimum(((steps / self.fps - self.clock) * self.camera_fps).astype(int), len(frames) - 1)
        self.clock = end
        return frames[index]

    def push(self, frames):
        """Camera frames in, Giant Fiber trace (one value per simulation step) out."""
        movie = self._upsample(self._canvas(frames))
        dt = 1 / self.fps
        with torch.no_grad():
            inputs = fly.receptor_inputs([movie])
            if self.state is None:
                # Adapt to the first frame for 0.5 s before reporting anything.
                self.state = self.network.steady_state(0.5, dt, 1)
                self._run(inputs[:, :1].expand(-1, int(0.5 * self.fps), -1, -1), dt)
            lattice = self._run(inputs, dt)
        # Motion anywhere: T4/T5 activity above rest, averaged over every column and direction.
        self.motion = np.maximum(lattice[0], 0).mean(-1)
        self._picture(lattice[0].reshape(-1, *self.grid.shape))
        cells = fly.lplc2(lattice.reshape(*lattice.shape[:2], *self.grid.shape), self.uv, self.preferred, self.weight)
        self.cells = cells[0].max(0)                  # each LPLC2's strongest response in this chunk
        return self._integrate(self.synapses * cells.sum(-1)[0])

    def _picture(self, nodes):
        """Each column's motion as a vector, T4/T5 above their slow running average (2 s), each subtype
        pointing along its preferred direction."""
        if self.rest is None:
            self.rest = nodes[0].copy()
        alpha = 1 / (2.0 * self.fps)
        peak = np.zeros_like(self.rest)
        for step in nodes:
            peak = np.maximum(peak, step - self.rest)
            self.rest += alpha * (step - self.rest)
        pref = np.stack([np.cos(np.radians(self.preferred)), np.sin(np.radians(self.preferred))], 1)
        self.flow = np.maximum(peak, 0).T @ pref      # (columns, 2): x right, y up
        self.subtypes = np.maximum(peak, 0).mean(1)   # T4a-d, T5a-d

    def _run(self, inputs, dt):
        net = self.network
        with simulation(net):
            net.stimulus.zero(1, inputs.shape[1])
            net.stimulus.add_input(inputs)
            x = net.stimulus()
            if self.params is None:
                net.clamp()
                self.params = net._param_api()
            out = []
            for i in range(x.shape[1]):
                self.state = net._next_state(self.params, self.state, x[:, i], dt)
                out.append(self.state.nodes.activity[..., self.keep])
        return torch.stack(out, 1).cpu().numpy()

    def _integrate(self, drive):
        """The Giant Fiber leaky integrator, continued from the previous chunk."""
        out = np.empty(len(drive))
        for i, d in enumerate(drive):
            self.gf += (d - self.gf) / (fly.TAU_S * self.fps)
            out[i] = self.gf
        return out


def serve(side=480, chunk=3):
    sink, sys.stdout = sys.stdout, sys.stderr      # anything the libraries print goes to stderr
    stream = Stream(50.0)
    size = chunk * side * side
    source = sys.stdin.buffer
    xy = fly.positions(stream.uv)
    layout = {"xy": np.round(xy, 2).tolist(), "lplc2": fly.centres(stream.uv, 30.0, xy).tolist(), "radius": 30.0,
              "subtypes": list(fly.MOTION), "preferred": np.round(stream.preferred, 1).tolist()}
    print("layout " + json.dumps(layout), file=sink, flush=True)
    print("ready", file=sink, flush=True)
    while True:
        data = source.read(size)
        if len(data) < size:
            return
        trace = stream.push(np.frombuffer(data, np.uint8).reshape(chunk, side, side))
        print(" ".join(f"{v:.4f}" for v in trace), file=sink, flush=True)
        print("motion " + " ".join(f"{v:.4f}" for v in stream.motion), file=sink, flush=True)
        print("flow " + " ".join(f"{v:.3f}" for v in stream.flow.ravel()), file=sink, flush=True)
        print("subtypes " + " ".join(f"{v:.4f}" for v in stream.subtypes), file=sink, flush=True)
        print("lplc2 " + " ".join(f"{v:.4f}" for v in stream.cells), file=sink, flush=True)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve()
        sys.exit()
    for path in sys.argv[1:]:
        clip = np.load(path)
        stream = Stream(50.0)
        stream.push(clip[:3])                       # warm-up and adaptation
        start, trace = time.perf_counter(), []
        for k in range(3, len(clip) - 2, 3):        # chunks of 3 camera frames, 100 ms
            trace.append(stream.push(clip[k:k + 3]))
        trace = np.concatenate(trace)
        took = time.perf_counter() - start
        print(f"{path}: {took / ((len(clip) - 3) / 30):.2f}x real time on "
              f"{'the GPU' if torch.cuda.is_available() else 'the CPU'}; Giant Fiber max {trace.max():.2f} "
              f"at {0.1 + trace.argmax() / stream.fps:.1f} s", flush=True)
