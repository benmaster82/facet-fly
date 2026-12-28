"""Trains the small network that reads T4/T5 for `pair_read`, its twin on the light alone for `pair_eye_read`,
one that reads T2, T2a and T3 too for `pair_t3_read`, and one that reads all of this for `pair_all_read` (experimental).
Writes readout.npz.

    python regions_train.py CACHE_FOLDER          # about an hour, on the CPU

The clips are those of regions_benchmark.py with seeds from 3000 on: the seeds that give the results (below 1000) are
never seen here. What it learns: is the object on this column now, given the last 250 ms of the 61 columns around.
"""
import os
import sys

if __name__ != "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # the clips are recorded in parallel: one thread each

from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # facet and the fly, at the root
import facet  # noqa: E402
import fly  # noqa: E402
import fly_stream  # noqa: E402
import regions  # noqa: E402
import regions_benchmark as bench  # noqa: E402
import regions_scenes as scenes  # noqa: E402

SCENES = ("object", "both", "shake", "rotation", "parallax")
VARIED = 4000                                                # from this seed on, objects of any size and brightness
CLIPS = [(scene, seed) for seed in (*range(3000, 3040), *range(VARIED, VARIED + 40)) for scene in SCENES]
CLIPS += [("parallax", seed) for seed in range(VARIED + 40, VARIED + 120)]           # the hardest scene, more of it
CLIPS += [("person", seed) for seed in range(10000, 10360)]                          # regions_scenes: an arm, large objects
DAVIS = os.environ.get("FACET_DAVIS")                         # folder of DAVIS 2017, or nothing: then without its clips
if DAVIS:
    CLIPS += [(name, seed) for name in scenes.davis_names(DAVIS, "train") for seed in (0, 1)]             # real videos
    CLIPS += [("photo", seed) for seed in range(20000, 20240)]                       # "person", with real textures
SIZES, CONTRASTS, NO_CONTRAST = (32, 112), (0, 60), 0.3      # pixels, brightness, share of clips at exactly 0
HIDDEN, EPOCHS, BATCH, SKIP = 128, 6, 512, 12
SMALL = 0.05                                                  # unit of the signal in memory, so float16 is enough
PER_CLIP = 900, 2500                                         # points taken on the object and anywhere


def settings(seed):
    """The object of a clip: the benchmark's own, or one drawn at random."""
    if seed < VARIED:
        return {"target": 64, "contrast": 50}
    rng = np.random.default_rng([seed, 200])
    size, contrast, none = int(rng.integers(*SIZES, endpoint=True)), float(rng.uniform(*CONTRASTS)), rng.random() < NO_CONTRAST
    return {"target": size, "contrast": 0.0 if none else contrast}


def record(job):
    """One clip as the two flies and the two eyes see it: T4/T5, T2, T2a, T3 (frames, 2, 11, 721), light, camera
    motion, and where the object is: its share of each column's square and of each cell."""
    folder, scene, seed = job
    path = folder / f"{scene}-{seed}.npz"
    if path.exists():
        return
    if scene == "person":
        frames, masks, _ = scenes.make_scene(seed)
    elif scene == "photo":
        frames, masks, _ = scenes.make_scene(seed, DAVIS, scenes.davis_names(DAVIS, "train" if seed >= 20000 else "val"))
    elif scene not in SCENES:
        frames, masks = scenes.davis_clip(DAVIS, scene, seed)
    else:
        bench.CLIP.update(settings(seed))
        frames, truth = bench.make_clip(scene, seed)
        masks = np.zeros(frames.shape, bool)
        for mask, (left, top, right, bottom) in zip(masks, truth["boxes"]):
            mask[top:bottom, left:right] = True
    predicted = regions.CameraOnly("auto", regions.READ_BLEND)
    streams = [regions.ObjectStream(camera_fps=facet.CAMERA_FPS) for _ in range(2)]
    neurons, light, motion = [], [], []
    for frame in frames:
        views = np.stack([frame, predicted.update(frame)])
        neurons.append([s.look(v[None]).max(0) for s, v in zip(streams, views)])
        light.append(fly.receptor_inputs(fly_stream.Stream._canvas(None, views)))
        motion.append(predicted.motion)
    np.savez(path, v=np.array(neurons, np.float32), l=np.array(light, np.float32), m=np.array(motion), **shares(masks))


def shares(masks):
    """The object's share of the square seen by each column, and of each cell of the default grid."""
    canvas = np.stack([np.asarray(Image.fromarray(np.uint8(255 * m)).resize((fly.SIZE, fly.SIZE)), np.float32) / 255 for m in masks])
    r = regions.grid(regions.Config(), facet.SIDE, facet.SIDE)
    return {"on": fly.receptor_inputs(canvas), "cells": np.array([[m[t:b, x:y].mean() for x, t, y, b in r] for m in masks], np.float32)}


def load(folder, scene, seed, kind):
    """(frames, channels, 722) signal, camera speed, and whether the object is on each column."""
    with np.load(folder / f"{scene}-{seed}.npz") as z:
        neurons, light = z["v"][:, 0] - z["v"][:, 1], (z["l"][:, 0] - z["l"][:, 1])[:, None]
        x = {"fly": neurons[:, :len(fly.MOTION)], "t3": neurons, "eye": light, "all": np.concatenate([neurons, light], 1)}[kind]
        motion, on = z["m"][:, :2] / 5, z["on"] > 0.5
    return np.pad(x, ((0, 0), (0, 0), (0, 1))).astype(np.float32), motion.astype(np.float32), on


def points(signal, motion, near, frame, column):
    """What the network reads for these columns at these frames, in the order of regions.Reader."""
    past = [signal[np.maximum(frame - lag, 0)[:, None], :, near[column]].reshape(len(frame), -1) for lag in regions.LAGS]
    return np.concatenate(past + [motion[frame]], 1).astype(np.float32)


def train(folder, kind, seed=0):
    rng, near = np.random.default_rng(seed), regions.neighbours()
    signal, motion, frame, column, truth, count = [], [], [], [], [], 0
    for scene, s in CLIPS:
        x, m, on = load(folder, scene, s, kind)
        on[:SKIP] = False
        f, c = np.nonzero(on)
        g, e = rng.integers(SKIP, len(on), PER_CLIP[1]), rng.integers(0, len(near), PER_CLIP[1])
        off, some = ~on[g, e], rng.permutation(len(f))[:PER_CLIP[0]]
        frame.append(np.r_[f[some], g[off]] + count)
        column.append(np.r_[c[some], e[off]])
        truth.append(np.r_[np.ones(len(some)), np.zeros(off.sum())])
        signal.append((x / SMALL).astype(np.float16))              # half the memory: 840 clips are 2 GB otherwise
        motion.append(m)
        count += len(on)
    motion, frame, column, truth = map(np.concatenate, (motion, frame, column, truth))
    truth, whole, count = truth.astype(np.float32)[:, None], np.empty((count, *signal[0].shape[1:]), np.float16), 0
    while signal:
        x = signal.pop(0)
        whole[count:count + len(x)] = x
        count += len(x)
    signal = whole
    scale = np.array([[SMALL * signal[:, k].astype(np.float32).std() + 1e-6] for k in range(signal.shape[1])], np.float32)
    for k in range(signal.shape[1]):
        signal[:, k] *= np.float16(SMALL / scale[k, 0])
    n = near.shape[1] * signal.shape[1] * len(regions.LAGS) + 2
    layers = [rng.normal(0, 1 / np.sqrt(n), (n, HIDDEN)), np.zeros(HIDDEN), rng.normal(0, 0.1, (HIDDEN, 1)), np.zeros(1)]
    layers = [p.astype(np.float32) for p in layers]
    first, second, t, total = [0 * p for p in layers], [0 * p for p in layers], 0, EPOCHS * (len(frame) // BATCH)
    for epoch in range(EPOCHS):
        loss = 0
        for batch in np.array_split(rng.permutation(len(frame)), len(frame) // BATCH):
            f, c, y = frame[batch], column[batch], truth[batch]
            z = points(signal, motion, near, f, c)
            a, b, c2, d = layers
            raw = z @ a + b
            keep = (rng.random(raw.shape) > 0.2).astype(np.float32) / 0.8
            hidden = np.maximum(raw, 0) * keep
            p = 1 / (1 + np.exp(-np.clip(hidden @ c2 + d, -30, 30)))
            loss -= np.log(np.where(y > 0, p, 1 - p) + 1e-9).mean()
            error = ((p - y) / len(batch)).astype(np.float32)
            back = (error @ c2.T) * keep * (raw > 0)
            t += 1
            rate = 1.5e-3 * 0.5 * (1 + np.cos(np.pi * t / total)) + 1e-6
            for i, slope in enumerate((z.T @ back, back.sum(0), hidden.T @ error, error.sum(0))):      # Adam, with decay
                first[i] = 0.9 * first[i] + 0.1 * slope
                second[i] = 0.999 * second[i] + 0.001 * slope * slope
                step = first[i] / (1 - 0.9 ** t) / (np.sqrt(second[i] / (1 - 0.999 ** t)) + 1e-8)
                layers[i] = (layers[i] - rate * (step + (0.02 * layers[i] if i in (0, 2) else 0))).astype(np.float32)
        print(f"{kind}: pass {epoch + 1} of {EPOCHS}, loss {loss / (len(frame) // BATCH):.4f}", flush=True)
    return {f"{kind}_{name}": value for name, value in zip(("scale", "a", "b", "c", "d"), (scale, *layers))}


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    with Pool(max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
        pool.map(record, [(folder, *clip) for clip in CLIPS], chunksize=1)
    np.savez_compressed(regions.READOUT, **{k: v for kind in ("fly", "eye", "t3", "all") for k, v in train(folder, kind).items()})
    print(regions.READOUT)


if __name__ == "__main__":
    main()
