"""Which parts of a video frame to look at (experimental): a grid of cells, scored by the fly or by a classic filter.

Every selector takes one frame at a time, so it can only use the past, and returns a Selection: for each cell
its score, its rectangle in the original frame and whether it is among the `budget` best. Grid, budget, time
window and tie rule are shared; only the score of a frame differs:

  classic    frame difference after undoing the camera's motion. No neurons.
  fly        T4/T5: length of each column's motion vector (fly_stream.Stream.flow), averaged over the
             columns whose centre falls in the cell.
  fly_field  the same after subtracting the mean vector of the whole eye, the `translation` facet already
             reports as wide-field cells would sum it. This is the fly's answer to a moving camera.
  eye        control: change of the light on the same 721 ommatidia, with no neuron simulated. What `fly` has
             over `eye` comes from the network; what they share comes from the visual encoder.

  pair       two flies: one sees the camera, the other the view predicted if only the camera had moved
             (CameraOnly). The score is the length of the difference between their motion vectors.
  pair_eye   control for `pair`: the difference of light between the same two views on the ommatidia, no neurons.

  pair_read      `pair` read by a small trained network and followed in time (Reader, Track): where the object is now.
  pair_eye_read  control for `pair_read`: the same network and the same tracker, trained on the light alone.
  pair_t3_read   `pair_read` with T2, T2a and T3 read next to T4/T5: neurons that answer to objects, whatever their direction.
  pair_all_read  `pair_t3_read` that also reads the light of its control: do the neurons add anything to it?
  pair_d1        `pair_read`, and d1 looks at the followed place about once a second; its answer comes a second late.
                 It needs Pithos serving d1 at D1_URL. These five always use the "auto" estimate and ignore `window`.

classic, pair and pair_eye undo the camera's motion with the same function, camera_motion(). Config.camera says what it
looks for: "shift", horizontal translation alone; "rigid", translation both ways and roll; "auto", the same or a still
camera, whichever explains the picture better.

The mapping from neurons to cells is geometry, not a fit: fly.positions() says where on the eye's canvas each
column samples the picture, and T4/T5 of a column are read out in that same order (convert_fly.lattice_nodes).
The eye is a hexagon over the centre square of the frame: cells with no column cannot be scored by the fly.
regions_benchmark.py checks the mapping on the real network and compares the selectors.
"""
import json
import os
import sys
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # facet and the fly, at the root
import facet  # noqa: E402
import fly  # noqa: E402
import fly_stream  # noqa: E402

LUMA = np.array([0.299, 0.587, 0.114], np.float32)      # as facet._capture
BLEND = 0.05                                            # CameraOnly: weight of the new frame, 20 frames of memory
READ_BLEND = 0.3                                        # the same for pair_read and its control: about 3 frames
MAX_SHIFT = 48                                          # pixels of the 480 square, per frame
EDGE, SLACK, CLOSE = 4.0, 0.15, 0.02                     # likely_motion: slope of an edge, error in small pixels, margin
SHRINK, FIT_STEPS = 4, 8                                # rigid_motion: size of the pictures it fits, most steps
READOUT = Path(__file__).resolve().parent / "readout.npz"     # made by regions_train.py
LAGS, RADIUS = (0, 2, 4, 7), 4                          # Reader: frames back, and columns around, that it reads
PLACE, SIZES = 20, (40, 64, 96, 150, 240)               # Track: pixels between places, sizes of the object it tries
TRUST, STRIDE = 0.06, 5.0                               # Track: weight of the evidence, places moved a frame
RESIZE, LEAK = 0.02, 0.5                                # Track: chance at each frame of another size, of a restart
D1_URL = os.environ.get("FACET_D1_URL", "http://127.0.0.1:8096")
D1_ASKS = "Does something stand out from the background, with clear borders of its own, in the middle of this picture?"
D1_DELAY, D1_FIRST, D1_CROP, D1_NEAR = 30, 12, 160, 40  # frames before the answer, first question; pixels


@dataclass(frozen=True)
class Config:
    columns: int = 8
    rows: int = 6
    budget: int = 6          # cells selected in every frame
    window: int = 3          # frames averaged, the current one and those before it (3 = 100 ms)
    camera: str = "shift"    # the camera's motion that classic, pair and pair_eye undo: "shift", "rigid" or "auto"


@dataclass(frozen=True)
class Selection:
    scores: np.ndarray       # (cells,), row by row; NaN where the selector sees nothing
    rects: np.ndarray        # (cells, 4): left, top, right, bottom in the original frame
    selected: np.ndarray     # (cells,) bool


def edges(length, parts):
    return np.rint(np.linspace(0, length, parts + 1)).astype(int)


def grid(config, height, width):
    """Rectangles of the cells in the original frame. The grid covers the centre square, all that facet looks at."""
    side = min(height, width)
    left, top = (width - side) // 2, (height - side) // 2
    x, y = left + edges(side, config.columns), top + edges(side, config.rows)
    return np.array([(x[c], y[r], x[c + 1], y[r + 1]) for r in range(config.rows) for c in range(config.columns)])


def top_cells(scores, budget):
    """The `budget` best cells. Equal scores: the first cell, row by row. NaN is never selected."""
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")[:budget]
    chosen = np.zeros(len(scores), bool)
    chosen[order] = True
    return chosen & ~np.isnan(scores)


def column_cells(config):
    """The grid cell in which each of the 721 columns has its centre."""
    x, y = (fly.positions(fly.columns()) * fly.SIZE / fly.FIELD_DEG).T       # canvas pixels from the centre
    col = ((fly.SIZE // 2 + 0.5 + x) / fly.SIZE * config.columns).astype(int)
    row = ((fly.SIZE // 2 + 0.5 - y) / fly.SIZE * config.rows).astype(int)
    return row * config.columns + col


class Selector:
    def __init__(self, config=Config()):
        self.config = config
        self.recent = deque(maxlen=config.window)

    def update(self, frame):
        """A frame, RGB or gray, uint8; its Selection."""
        gray = facet.square(frame)
        if gray.ndim == 3:
            gray = (gray @ LUMA).astype(np.uint8)
        self.recent.append(self.score(gray))
        scores = np.mean(self.recent, axis=0)
        return Selection(scores, grid(self.config, *frame.shape[:2]), top_cells(scores, self.config.budget))


class Classic(Selector):
    def __init__(self, config=Config()):
        super().__init__(config)
        self.before, self.motion = None, (0.0, 0.0, 0.0)
        self.x, self.y = edges(facet.SIDE, config.columns), edges(facet.SIDE, config.rows)

    def score(self, gray):
        now = gray.astype(np.float32)
        before, self.before = self.before, now
        if before is None:
            return np.zeros(self.config.columns * self.config.rows)
        self.motion = camera_motion(before, now, self.config.camera)
        moved, valid = carry(before, self.motion)                   # not valid: just come into view, no evidence
        change = np.abs(now - moved) * valid
        total = np.add.reduceat(np.add.reduceat(change, self.y[:-1], 0), self.x[:-1], 1)
        count = np.add.reduceat(np.add.reduceat(valid.astype(int), self.y[:-1], 0), self.x[:-1], 1)
        return (total / np.maximum(count, 1)).ravel().astype(float)


def horizontal_shift(before, now):
    """Pixels the picture moved to the right between two frames: phase correlation of the rows, summed."""
    taper = np.hanning(now.shape[1]).astype(np.float32)
    a, b = (np.fft.rfft((p - p.mean(1, keepdims=True)) * taper, axis=1) for p in (before, now))
    cross = (a.conj() * b).sum(0)
    size = np.abs(cross)
    if size.max() < 1e-6:
        return 0.0
    match = np.fft.irfft(cross / (size + 1e-3 * size.max()), now.shape[1])
    lags = np.arange(-MAX_SHIFT, MAX_SHIFT + 1)
    match = match[lags]
    k = int(match.argmax())
    if k in (0, len(lags) - 1):
        return float(lags[k])
    left, peak, right = match[k - 1:k + 2]
    return float(lags[k] + 0.5 * (left - right) / (left - 2 * peak + right))


def camera_motion(before, now, camera):
    """(right, down, angle): the point x, y of `now`, from the centre, was in `before` at R(angle) (x, y) + (right, down)."""
    if camera == "shift":
        return -horizontal_shift(before, now), 0.0, 0.0
    return rigid_motion(before, now) if camera == "rigid" else likely_motion(before, now)


def likely_motion(before, now):
    """A large object can pass for the camera. So three guesses compete: still, rigid_motion(), and rigid_motion()
    started from a still camera. The one that explains more of the picture's edges wins; still, if they are close."""
    n = facet.SIDE // SHRINK
    a, b = (p.reshape(n, SHRINK, n, SHRINK).mean((1, 3)) for p in (before, now))
    slope_y, slope_x = np.gradient(b)
    slope = np.hypot(slope_x, slope_y)
    y, x = np.mgrid[:n, :n] - (n - 1) / 2

    def explained(motion):
        right, down, angle = motion[0] / SHRINK, motion[1] / SHRINK, motion[2]
        at = np.stack([np.sin(angle) * x + np.cos(angle) * y + down, np.cos(angle) * x - np.sin(angle) * y + right]) + (n - 1) / 2
        edge = ((at >= 0) & (at <= n - 1)).all(0) & (slope > EDGE)
        return (np.abs(map_coordinates(a, at[:, edge], order=1) - b[edge]) < SLACK * slope[edge]).sum() / max((slope > EDGE).sum(), 1)

    still = (0.0, 0.0, 0.0)
    best, most = still, explained(still) + CLOSE
    for guess in (rigid_motion(before, now), rigid_motion(before, now, still)):
        share = explained(guess)
        if share > most:
            best, most = guess, share
    return best


def rigid_motion(before, now, start=None):
    """Translation by phase correlation, then translation and roll together by least squares on the brightness, on
    pictures four times smaller. Points that do not fit (an object, nearer things) lose their weight."""
    n = facet.SIDE // SHRINK
    before, now = (p.reshape(n, SHRINK, n, SHRINK).mean((1, 3)) for p in (before, now))
    if start is None:
        taper = np.hanning(n)[:, None] * np.hanning(n)
        a, b = (np.fft.rfft2((p - p.mean()) * taper) for p in (before, now))
        cross = a * b.conj()
        size = np.abs(cross)
        if size.max() < 1e-6:
            return 0.0, 0.0, 0.0
        lags = np.arange(-MAX_SHIFT // SHRINK, MAX_SHIFT // SHRINK + 1)
        match = np.fft.irfft2(cross / (size + 1e-3 * size.max()), (n, n))[np.ix_(lags, lags)]
        down, right = lags[np.array(np.unravel_index(match.argmax(), match.shape))]
        move = np.array([right, down, 0.0])
    else:
        move = np.array(start)
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    slope_y, slope_x = np.gradient(before)
    for _ in range(FIT_STEPS):
        c, s = np.cos(move[2]), np.sin(move[2])
        rx, ry = c * x - s * y, s * x + c * y
        at = np.stack([ry + move[1], rx + move[0]]) + (n - 1) / 2
        inside = ((at >= 0) & (at <= n - 1)).all(0)
        if inside.mean() < 0.1:                                         # lost: the two pictures hardly overlap
            return 0.0, 0.0, 0.0
        at = at[:, inside]
        value, gx, gy = (map_coordinates(p, at, order=1) for p in (before, slope_x, slope_y))
        error = now[inside] - value
        turn = gy * rx[inside] - gx * ry[inside]
        limit = 4.7 * 1.48 * np.median(np.abs(error)) + 1e-3            # Tukey's weights
        weight = np.maximum(1 - (error / limit) ** 2, 0) ** 2
        slopes = np.stack([gx, gy, turn])
        square = (slopes * weight) @ slopes.T
        step = np.linalg.solve(square + 1e-6 * (np.trace(square) + 1e-6) * np.eye(3), (slopes * weight) @ error)
        move = move + step
        if np.abs(step * (1, 1, n / 2)).max() < 0.002:
            break
    return float(move[0] * SHRINK), float(move[1] * SHRINK), float(move[2])


def carry(picture, motion):
    """The picture as the camera would see it after that motion, and where it was in view before."""
    right, down, angle = motion
    side = facet.SIDE
    if down == 0 and angle == 0:
        source = np.arange(side) + right
        valid = (source >= 0) & (source <= side - 1)
        source = source.clip(0, side - 1)
        low = np.minimum(source.astype(int), side - 2)
        part = (source - low).astype(np.float32)
        return picture[:, low] * (1 - part) + picture[:, low + 1] * part, np.broadcast_to(valid, picture.shape)
    x = np.arange(side) - (side - 1) / 2
    y = x[:, None]
    at = np.stack([np.sin(angle) * x + np.cos(angle) * y + down, np.cos(angle) * x - np.sin(angle) * y + right]) + (side - 1) / 2
    valid = ((at >= 0) & (at <= side - 1)).all(0)
    return map_coordinates(picture, at, order=1, mode="nearest"), valid


class Columns(Selector):
    """Scores that start from one value per column of the eye."""

    def __init__(self, config=Config()):
        super().__init__(config)
        self.cells = column_cells(config)
        self.count = np.bincount(self.cells, minlength=config.columns * config.rows)

    def pool(self, values):
        total = np.bincount(self.cells, values, minlength=len(self.count))
        return np.where(self.count > 0, total / np.maximum(self.count, 1), np.nan)


class Fly(Columns):
    wide_field = False

    def __init__(self, config=Config()):
        super().__init__(config)
        self.stream = fly_stream.Stream(camera_fps=facet.CAMERA_FPS)

    def score(self, gray):
        self.stream.look(gray[None])               # as push(), without LPLC2 and the Giant Fiber: not used here
        flow = self.stream.flow
        if self.wide_field:
            flow = flow - flow.mean(0)
        return self.pool(np.hypot(*flow.T))


class FlyField(Fly):
    wide_field = True


class Eye(Columns):
    """The encoder alone: Stream's own canvas and ommatidia, the network never runs."""

    def __init__(self, config=Config()):
        super().__init__(config)
        self.before = None

    def score(self, gray):
        light = fly.receptor_inputs(fly_stream.Stream._canvas(None, gray[None]))[0]
        before, self.before = self.before, light
        return self.pool(np.zeros(len(light)) if before is None else np.abs(light - before))


class CameraOnly:
    """The view predicted if only the camera had moved: a background remembered from the past frames, carried along
    by the camera's motion, found as `classic` finds it but against the memory itself, so errors do not add up. The
    present frame gives the motion, fills what has just come into view and enters the memory with weight `blend`, so
    what moves by itself is mostly averaged away."""

    def __init__(self, camera="shift", blend=BLEND):
        self.camera, self.blend, self.memory, self.motion = camera, blend, None, (0.0, 0.0, 0.0)

    def update(self, gray):
        now = gray.astype(np.float32)
        if self.memory is None:
            self.memory = now
            return gray
        self.motion = camera_motion(self.memory, now, self.camera)
        moved, valid = carry(self.memory, self.motion)
        view = np.where(valid, moved, now)
        self.memory = view + self.blend * (now - view)
        return np.rint(view).astype(np.uint8)


class Pair(Columns):
    def __init__(self, config=Config()):
        super().__init__(config)
        self.predicted = CameraOnly(config.camera)
        self.streams = [fly_stream.Stream(camera_fps=facet.CAMERA_FPS) for _ in range(2)]

    def score(self, gray):
        for stream, view in zip(self.streams, (gray, self.predicted.update(gray))):
            stream.look(view[None])
        real, camera = self.streams
        return self.pool(np.hypot(*(real.flow - camera.flow).T))


class PairEye(Columns):
    def __init__(self, config=Config()):
        super().__init__(config)
        self.predicted = CameraOnly(config.camera)

    def score(self, gray):
        views = np.stack([gray, self.predicted.update(gray)])
        real, camera = fly.receptor_inputs(fly_stream.Stream._canvas(None, views))
        return self.pool(np.abs(real - camera))


def neighbours():
    """For each column, the 61 columns within RADIUS of it; 721 where the eye has ended."""
    uv, near = fly.columns(), range(-RADIUS, RADIUS + 1)
    index = {tuple(c): i for i, c in enumerate(uv.tolist())}
    return np.array([[index.get((u + a, v + b), len(uv)) for a in near for b in near if abs(a + b) <= RADIUS] for u, v in uv.tolist()])


class Reader:
    """A network of one hidden layer, the same for every column: from the last 250 ms of the signal around a column
    and the camera's speed, the logit that the object is on that column now. Trained by regions_train.py."""

    def __init__(self, kind):
        with np.load(READOUT) as z:
            self.scale, *self.layers = (z[f"{kind}_{name}"] for name in ("scale", "a", "b", "c", "d"))
        self.near, self.past = neighbours(), deque(maxlen=LAGS[-1] + 1)

    def read(self, signal, motion):
        """`signal` (channels, 721) of this frame; the logits (721,)."""
        self.past.append(np.pad(signal, ((0, 0), (0, 1))).astype(np.float32) / self.scale)
        x = [self.past[max(len(self.past) - 1 - lag, 0)][:, self.near].transpose(1, 2, 0).reshape(len(self.near), -1) for lag in LAGS]
        x.append(np.tile(np.float32(motion[:2]) / 5, (len(self.near), 1)))
        a, b, c, d = self.layers
        return (np.maximum(np.concatenate(x, 1) @ a + b, 0) @ c + d)[:, 0]


class Track:
    """Where one object probably is and how large, over a grid of places and a few SIZES: moved and blurred at each
    frame, then weighted by the evidence. The past alone, but evidence about a past frame (d1's) can still be added
    later."""

    def __init__(self, config):
        n = facet.SIDE // PLACE
        x, y = np.meshgrid(np.arange(n) * PLACE + PLACE // 2, np.arange(n) * PLACE + PLACE // 2)
        self.x, self.y = x.ravel(), y.ravel()
        at = fly.positions(fly.columns()) * facet.SIDE / fly.FIELD_DEG * (1, -1) + facet.SIDE / 2
        spacing = fly.COLUMN_PX * facet.SIDE / fly.SIZE
        r = grid(config, facet.SIDE, facet.SIDE)
        under, seen, share = [], [], []
        for size in SIZES:
            half = size / 2
            on = (np.abs(at[:, 0] - self.x[:, None]) <= half) & (np.abs(at[:, 1] - self.y[:, None]) <= half)
            under.append(on)
            seen.append(on.sum(1) >= (size / spacing) ** 2 / 3)          # at least a third of it on the eye
            w = np.minimum(r[:, 2], self.x[:, None] + half) - np.maximum(r[:, 0], self.x[:, None] - half)
            h = np.minimum(r[:, 3], self.y[:, None] + half) - np.maximum(r[:, 1], self.y[:, None] - half)
            share.append(np.maximum(w, 0) * np.maximum(h, 0) / size ** 2)
        self.under, self.seen = np.stack(under).astype(np.float32), np.stack(seen)      # (sizes, places, columns), (sizes, places)
        self.share = np.stack(share)                        # of the object at each place, in each cell
        self.shape, self.start = (len(SIZES), n, n), self.seen / self.seen.sum()
        self.belief, self.evidence = [self.start], []       # before the first frame and after each; one per frame

    def _step(self, belief, evidence):
        moved = gaussian_filter(belief.reshape(self.shape), (0, STRIDE, STRIDE), mode="nearest").reshape(belief.shape)
        moved = moved / moved.sum()
        moved = (1 - RESIZE) * moved + RESIZE * moved.mean(0)
        moved = (1 - LEAK) * moved + LEAK * self.start
        out = moved * np.exp(evidence - evidence[self.seen].max()) * self.seen
        return out / out.sum()

    def update(self, logits):
        self.evidence.append(self.under @ np.clip(logits, -6, 6) * TRUST)
        self.belief.append(self._step(self.belief[-1], self.evidence[-1]))
        del self.belief[:-D1_DELAY - 2], self.evidence[:-D1_DELAY - 1]

    def add(self, evidence, ago):
        """Evidence about the frame `ago` frames before the last one: everything since then is worked out again."""
        self.evidence[-1 - ago] = self.evidence[-1 - ago] + evidence
        for k in range(ago, -1, -1):
            self.belief[-1 - k] = self._step(self.belief[-2 - k], self.evidence[-1 - k])

    def best(self):
        k = int(self.belief[-1].sum(0).argmax())
        return int(self.x[k]), int(self.y[k])

    def scores(self):
        """For each cell, the part of the object expected in it."""
        return np.einsum("sp,spc->c", self.belief[-1], self.share)


class ObjectStream(fly_stream.Stream):
    """A fly of which T2, T2a and T3 are read too, after the 8 T4/T5 subtypes. In FlyVis's order of the cell types they
    come just before T4a, 721 neurons each, with the columns in the same order."""

    def __init__(self, **options):
        super().__init__(**options)
        first, n = self.network.grid[:1], self.network.grid.shape[1]
        self.network.grid = np.concatenate([self.network.grid, first - 3 * n, first - 2 * n, first - n])

    def _picture(self, nodes):
        super()._picture(nodes[:, :len(fly.MOTION)])


class PairRead(Columns):
    kind, fly_kind = "fly", fly_stream.Stream

    def __init__(self, config=Config()):
        super().__init__(config)
        self.recent = deque(maxlen=1)                       # Track does the averaging
        self.predicted, self.reader, self.track = CameraOnly("auto", READ_BLEND), Reader(self.kind), Track(config)
        self.streams = [self.fly_kind(camera_fps=facet.CAMERA_FPS) for _ in range(2)] if self.fly_kind else None

    def neurons(self, views):
        """What the neurons say of the real view minus what they say of the predicted one: (subtypes, 721)."""
        real, camera = (s.look(v[None]).max(0) for s, v in zip(self.streams, views))
        return real - camera

    def light(self, views):
        """The same difference on the ommatidia: (1, 721)."""
        real, camera = fly.receptor_inputs(fly_stream.Stream._canvas(None, views))
        return (real - camera)[None]

    def signal(self, views):
        return self.neurons(views)

    def score(self, gray):
        signal = self.signal(np.stack([gray, self.predicted.update(gray)]))
        self.track.update(self.reader.read(signal, self.predicted.motion))
        return np.where(self.count > 0, self.track.scores(), np.nan)


class PairT3Read(PairRead):
    """`pair_read` with T2, T2a and T3 next to T4/T5. The network is the same, only more of it is read."""
    kind, fly_kind = "t3", ObjectStream


class PairEyeRead(PairRead):
    kind, fly_kind = "eye", None

    def signal(self, views):
        return self.light(views)


class PairAllRead(PairT3Read):
    kind = "all"

    def signal(self, views):
        return np.concatenate([self.neurons(views), self.light(views)])


def ask_d1(picture):
    """How sure d1 is, 0-1, that something stands in the middle of the picture."""
    body = {"images": [facet.data_url(picture)], "questions": {"q": {"type": "noul", "instructions": D1_ASKS}}}
    request = urllib.request.Request(D1_URL + "/v1/systemone", headers={"Content-Type": "application/json"},
                                     data=json.dumps(body).encode())
    with urllib.request.urlopen(request, timeout=60) as answer:
        return float(json.loads(answer.read())["answers"]["q"]["noul"])


class PairD1(PairRead):
    """The question is asked at once and waited for, but the answer is used only D1_DELAY frames later, as live."""

    def __init__(self, config=Config(), ask=ask_d1):
        super().__init__(config)
        self.ask, self.frame, self.waiting = ask, -1, None
        self.answers = []                                   # (frame, x, y, answer), for the record

    def score(self, gray):
        self.frame += 1
        scores = super().score(gray)
        if self.waiting and self.frame == self.waiting[0] + D1_DELAY:
            _, x, y, sure = self.waiting
            near = (np.abs(self.track.x - x) <= D1_NEAR) & (np.abs(self.track.y - y) <= D1_NEAR)
            self.track.add(near * np.log(sure / (1 - sure)), D1_DELAY)
            self.waiting, scores = None, np.where(self.count > 0, self.track.scores(), np.nan)
        if self.waiting is None and self.frame >= D1_FIRST:
            x, y = self.track.best()
            crop = np.pad(gray, D1_CROP // 2, mode="edge")[y:y + D1_CROP, x:x + D1_CROP]
            sure = self.ask(Image.fromarray(crop).convert("RGB").resize((320, 320)))
            self.answers.append((self.frame, x, y, sure))
            self.waiting = (self.frame, x, y, min(max(sure, 0.03), 0.97))
        return scores


SELECTORS = {"classic": Classic, "fly": Fly, "fly_field": FlyField, "eye": Eye, "pair": Pair, "pair_eye": PairEye,
             "pair_read": PairRead, "pair_eye_read": PairEyeRead, "pair_t3_read": PairT3Read,
             "pair_all_read": PairAllRead, "pair_d1": PairD1}
