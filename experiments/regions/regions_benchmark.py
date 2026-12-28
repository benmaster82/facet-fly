"""Does the fly find moving objects better than a classic filter, looking at the same area? (experimental)

    python regions_benchmark.py                          # clips, metrics, CSV files in regions_out/
    python regions_benchmark.py --overlay                # plus a video per scene with grid and chosen cells
    python regions_benchmark.py --video clip.mp4         # no metrics: the overlay on a video of yours

Three scenes, each with several seeds: `object` (still camera, moving object), `camera` (moving camera, still
scene) and `both`. For one seed, `object` and `both` have the same object on the same path in the picture: only the
camera differs. Three harder cameras (--scenes harder) add one motion each to the pan of `both`, on the same
background: `shake` (vertical tremor), `rotation` (roll about the centre) and `parallax` (nearer things covering part
of the view and moving faster); `shake_camera` and so on are the same without the object. Selectors get the frames alone; boxes and camera path are used only to compute the metrics.

`cells_active` counts cells over a limit fixed beforehand on other seeds, by the same rule for every selector: half
the median score of the strongest cell on the object, with a still camera. So it reads "cells that look like a
moving object". CPU time is measured apart, one selector at a time, after the parallel run of the clips.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")            # clips run in parallel: one thread each
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import av  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # facet and the fly, at the root
import facet  # noqa: E402
import fly  # noqa: E402
import regions  # noqa: E402

SCENES = ("object", "camera", "both")
HARDER = ("shake", "rotation", "parallax", "shake_camera", "rotation_camera", "parallax_camera")
SHAKE_PX = 6.0           # vertical tremor, two sines of 2-4 Hz of this size together: up to about 4 pixels a frame
ROLL_DEG = 6.0           # roll to either side at 0.5 Hz: up to about 2.6 pixels a frame at the edge of the picture
NEAR = 1.8               # how much faster than the background the nearer things move
NEAR_SHARE = 0.3         # and the part of the view they cover
PAD = 64                 # background added all round for shake and roll
CLIP = {"side": facet.SIDE, "fps": facet.CAMERA_FPS, "frames": 90, "target": 64, "camera_px": 3.0, "sway_px": 20.0,
        "noise": 1.5, "contrast": 50}      # contrast: mean brightness of the object against the background, + or -
WARMUP = 15              # first frames left out of the metrics: the fly's running average settles
LOST = 0.5               # a frame loses the target when less than this part of its box is selected
CALIBRATION = 1000       # seeds from here on set the limits and never enter the results


# -- clips ------------------------------------------------------------------
def texture(rng, height, width):
    """Blobs of three sizes, the larger ones wide enough for the fly's ommatidia (about 15 pixels)."""
    out = sum(w * (t / t.std()) for w, t in ((w, gaussian_filter(rng.normal(size=(height, width)), s))
                                            for s, w in ((3, 0.5), (10, 1.0), (30, 1.0))))
    return (out - out.mean()) / out.std()


def make_clip(scene, seed):
    """Frames (n, side, side) uint8 and what is true of them: camera path and target box, both per frame."""
    side, n, size = CLIP["side"], CLIP["frames"], CLIP["target"]
    rng = np.random.default_rng(seed)                     # the same draws in every scene
    t = np.arange(n) / CLIP["fps"]
    direction, phase = rng.choice([-1, 1]), rng.uniform(0, 2 * np.pi, 3)
    camera = direction * (CLIP["camera_px"] * np.arange(n) + CLIP["sway_px"] * (np.sin(3 * t + phase[0]) - np.sin(phase[0])))
    fx, fy = rng.uniform(0.25, 0.4, 2)
    centre = side / 2 + np.stack([130 * np.sin(2 * np.pi * fx * t + phase[1]), 110 * np.sin(2 * np.pi * fy * t + phase[2])], 1)
    margin = int(CLIP["camera_px"] * n + 2 * CLIP["sway_px"]) + 2
    room = (120 + 30 * texture(rng, side, side + 2 * margin)).astype(np.float32)
    thing = 120 + CLIP["contrast"] * rng.choice([-1, 1]) + 25 * texture(rng, size, size)
    noise = np.random.default_rng([seed, (SCENES + HARDER).index(scene)])
    if scene == "object":
        camera = np.zeros(n)
    kind = scene.removesuffix("_camera") if scene in HARDER else None
    extra, view = harder_camera(kind, seed, room, camera, margin) if kind else ({}, None)
    frames, boxes = [], []
    for i, (c, middle) in enumerate(zip(camera, centre)):
        x = margin + c + np.arange(side)
        low = np.floor(x).astype(int)
        part = (x - low).astype(np.float32)
        picture = room[:, low] * (1 - part) + room[:, low + 1] * part
        if kind:
            picture = view(i)
        if not scene.endswith("camera"):
            left, top = np.rint(middle - size / 2).astype(int)
            picture[top:top + size, left:left + size] = thing
            boxes.append([int(left), int(top), int(left + size), int(top + size)])
        frames.append(np.clip(picture + CLIP["noise"] * noise.standard_normal(picture.shape, np.float32), 0, 255).astype(np.uint8))
    truth = {"scene": scene, "seed": seed, "clip": CLIP, "camera_x": np.round(camera, 3).tolist(), "boxes": boxes or None, **extra}
    return np.stack(frames), truth


def harder_camera(kind, seed, room, camera, margin):
    """What the camera does besides panning, for the clip's record, and the background it sees at each frame."""
    side, t = CLIP["side"], np.arange(len(camera)) / CLIP["fps"]
    rng = np.random.default_rng([seed, 100])              # apart, so the pan and the object stay those of `both`
    if kind == "parallax":
        wide = side + 2 * int(np.ceil(NEAR * margin))
        near = (120 + 30 * texture(rng, side, wide)).astype(np.float32)
        shape = gaussian_filter(rng.normal(size=(side, wide)), 25)
        mask = (shape > np.quantile(shape, 1 - NEAR_SHARE)).astype(np.float32)

        def view(i):
            pictures = []
            for layer, x in ((room, margin + camera[i]), (near, (wide - side) / 2 + NEAR * camera[i]), (mask, (wide - side) / 2 + NEAR * camera[i])):
                x = x + np.arange(side)
                low = np.floor(x).astype(int)
                part = (x - low).astype(np.float32)
                pictures.append(layer[:, low] * (1 - part) + layer[:, low + 1] * part)
            far, close, share = pictures
            return far * (1 - share) + close * share
        return {"near_speed": NEAR, "near_share": NEAR_SHARE}, view
    tremor, roll = np.zeros(len(t)), np.zeros(len(t))
    if kind == "shake":
        tremor = SHAKE_PX / 2 * np.sin(2 * np.pi * rng.uniform(2, 4, (2, 1)) * t + rng.uniform(0, 2 * np.pi, (2, 1))).sum(0)
    else:
        roll = np.radians(ROLL_DEG) * np.sin(np.pi * t + rng.uniform(0, 2 * np.pi))
    big, from_centre = np.pad(room, PAD, mode="reflect"), np.arange(side) - (side - 1) / 2

    def view(i):
        x, y = from_centre[None], from_centre[:, None]
        across = x * np.cos(roll[i]) - y * np.sin(roll[i]) + (side - 1) / 2 + PAD + margin + camera[i]
        down = x * np.sin(roll[i]) + y * np.cos(roll[i]) + (side - 1) / 2 + PAD + tremor[i]
        return map_coordinates(big, [down, across], order=1)
    return {"camera_y": np.round(tremor, 3).tolist(), "roll_deg": np.round(np.degrees(roll), 3).tolist()}, view


# -- metrics ----------------------------------------------------------------
def covered(rects, box):
    """Share of the box's area inside each rectangle (they do not overlap)."""
    w = np.minimum(rects[:, 2], box[2]) - np.maximum(rects[:, 0], box[0])
    h = np.minimum(rects[:, 3], box[3]) - np.maximum(rects[:, 1], box[1])
    return np.maximum(w, 0) * np.maximum(h, 0) / ((box[2] - box[0]) * (box[3] - box[1]))


def motion_error(motion, truth, i):
    """Pixels between where a selector puts the background in the frame before and where it was, mean of the picture.
    With parallax, the background is the farther layer."""
    x, y = (np.mgrid[:9, :9] / 8 - 0.5) * (CLIP["side"] - 1)
    turn = lambda a, x, y: (x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a))      # noqa: E731
    path = [truth["camera_x"], truth.get("camera_y") or [0] * (i + 1), truth.get("roll_deg") or [0] * (i + 1)]
    (x0, y0, a0), (x1, y1, a1) = ([p[k] for p in path] for k in (i - 1, i))
    wx, wy = turn(np.radians(a1), x, y)
    tx, ty = turn(-np.radians(a0), wx + x1 - x0, wy + y1 - y0)
    ex, ey = turn(motion[2], x, y)
    return float(np.hypot(ex + motion[0] - tx, ey + motion[1] - ty).mean())


class Replay:
    """The flow of a Stream that has already seen the clip: `fly` and `fly_field` read the same simulation."""

    def __init__(self, flows):
        self.flows = iter(flows)

    def look(self, _):
        self.flow = next(self.flows)


def run_clip(job):
    """Every selector on one clip: rows per frame and, for the camera scene, per cell."""
    scene, seed, config, out, save, modes = job
    frames, truth = make_clip(scene, seed)
    if out:
        truth["sha256"] = hashlib.sha256(frames.tobytes()).hexdigest()
        (out / "clips" / f"{scene}-{seed}.json").write_text(json.dumps(truth), encoding="utf-8")
        if save:
            np.save(out / "clips" / f"{scene}-{seed}.npy", frames)
    rows, cells, flows = [], [], []
    for mode in ("full", *modes):
        selector = None if mode == "full" else regions.SELECTORS[mode](config)
        if mode == "fly_field" and flows:
            selector.stream = Replay(flows)
        for i, frame in enumerate(frames):
            result = selector and selector.update(frame)
            if mode == "fly":
                flows.append(selector.stream.flow)
            if i < WARMUP:
                continue
            row = {"scene": scene, "seed": seed, "mode": mode, "frame": i}
            box = truth["boxes"] and truth["boxes"][i]
            if selector is None:
                row.update(pixels=1.0, cells="", coverage=1.0 if box else "", best_possible=1.0 if box else "")
                rows.append(row)
                continue
            r, chosen = result.rects, result.selected
            area = (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
            row.update(pixels=area[chosen].sum() / frame.size, cells=int(chosen.sum()), scores=result.scores)
            if box:
                part = covered(r, box)
                row.update(coverage=part[chosen].sum(), best_possible=np.sort(part)[-config.budget:].sum(),
                           seen=part[~np.isnan(result.scores)].sum(), target_score=np.nanmax(result.scores[part > 0]))
            undone = getattr(selector, "predicted", selector)
            if hasattr(undone, "motion"):
                row["camera_error"] = motion_error(undone.motion, truth, i)
            rows.append(row)
            if scene.endswith("camera") and out:
                cells += [{"scene": scene, "seed": seed, "mode": mode, "frame": i, "cell": k, "left": a[0], "top": a[1], "right": a[2],
                           "bottom": a[3], "score": f"{s:.5g}", "selected": int(c)}
                          for k, (a, s, c) in enumerate(zip(r.tolist(), result.scores, chosen))]
    return rows, cells


def mean(rows, key):
    values = [r[key] for r in rows if r.get(key, "") != ""]
    return float(np.mean(values)) if values else ""


def summarise(rows):
    out = {"frames": len(rows), "pixels_pct": 100 * mean(rows, "pixels"), "cells_selected": mean(rows, "cells"),
           "cells_active": mean(rows, "cells_active"), "score_median": mean(rows, "score_median"), "score_max": mean(rows, "score_max")}
    hits = [r["coverage"] for r in rows if r.get("coverage", "") != ""]
    if hits:
        out.update(coverage_pct=100 * np.mean(hits), lost_frames=sum(h < LOST for h in hits), missed_frames=sum(h == 0 for h in hits),
                   lost_pct=100 * np.mean(np.array(hits) < LOST), best_possible_pct=100 * mean(rows, "best_possible"))
        seen = mean(rows, "seen")
        out["target_seen_pct"] = 100 * seen if seen != "" else ""
    out["camera_error_px"] = mean(rows, "camera_error")
    return out


def write(path, rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, names)
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def cpu_ms(config, modes):
    """CPU milliseconds a frame for each selector, alone on the machine: whole clips, since Windows counts CPU time
    in steps of 16 ms. For the fly it holds the eye, the whole network and the reading of T4/T5."""
    frames, _ = make_clip("both", CALIBRATION)
    out = {"full": 0.0}
    for mode in modes:
        selector = regions.SELECTORS[mode](config)
        selector.update(frames[0])                        # half a second of adaptation, once per video
        start = time.process_time()
        for frame in frames[1:]:
            selector.update(frame)
        out[mode] = 1000 * (time.process_time() - start) / (len(frames) - 1)
    return out


def probe_cell(job):
    """The mapping on the real network: a small dark square jitters on a gray picture, where the columns of one
    cell look (the middle of the cell, except at the border of the eye).
    Returns that cell and the most active one, which should be the same."""
    config, k = job
    selector = regions.Fly(config)
    x, y = fly.positions(fly.columns())[selector.cells == k].mean(0) * facet.SIDE / fly.FIELD_DEG
    x, y = round(facet.SIDE / 2 + x), round(facet.SIDE / 2 - y)
    for i in range(9):
        frame = np.full((facet.SIDE, facet.SIDE), 128, np.uint8)
        at = x + (-8, 0, 8, 0)[i % 4]
        frame[max(y - 12, 0):y + 12, max(at - 12, 0):at + 12] = 20
        scores = selector.update(frame).scores
    return int(k), int(np.nanargmax(scores))


# -- pictures ---------------------------------------------------------------
def overlay(path, frames, config, modes=("classic", "fly", "fly_field"), boxes=None):
    """The selectors side by side: the grid, the chosen cells in amber, the target's box in white."""
    selectors = [regions.SELECTORS[m](config) for m in modes]
    file = av.open(str(path), "w")
    stream = file.add_stream("libx264", rate=facet.CAMERA_FPS, options={"crf": "20"})
    for i, frame in enumerate(frames):
        panels = []
        for mode, selector in zip(modes, selectors):
            result = selector.update(frame)
            image = Image.fromarray(frame).convert("RGB")
            draw = ImageDraw.Draw(image)
            for rect in result.rects.tolist():
                draw.rectangle(rect, outline=(90, 95, 105))
            for rect in result.rects[result.selected].tolist():
                draw.rectangle(rect, outline=(255, 180, 40), width=4)
            if boxes:
                draw.rectangle(boxes[i], outline=(255, 255, 255), width=2)
            draw.text((8, 6), mode, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            panels.append(np.asarray(image))
        picture = np.concatenate(panels, 1)
        picture = picture[:picture.shape[0] // 2 * 2, :picture.shape[1] // 2 * 2]
        if i == 0:
            codec = stream.codec_context
            codec.width, codec.height, codec.pix_fmt = picture.shape[1], picture.shape[0], "yuv420p"
        file.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(picture), format="rgb24")))
    file.mux(stream.encode())
    file.close()
    print(path, flush=True)


def set_clip(clip):
    """In each process of the pool: the clip's settings, as given on the command line."""
    CLIP.update(clip)


def overlay_scene(out, scene, config, modes):
    frames, truth = make_clip(scene, 0)
    overlay(out / f"{scene}.mp4", frames, config, modes, truth["boxes"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grid", default="8x6", help="columns x rows (8x6)")
    ap.add_argument("--budget", type=int, default=6, help="cells selected in every frame (6)")
    ap.add_argument("--window", type=int, default=3, help="frames averaged, all in the past (3)")
    ap.add_argument("--camera", choices=("shift", "rigid", "auto"), default="shift",
                    help="camera motion undone by classic, pair and pair_eye: horizontal (shift), both ways and roll (rigid), or rigid unless the camera looks still (auto)")
    ap.add_argument("--seeds", type=int, default=10, help="clips per scene (10)")
    ap.add_argument("--scenes", default=",".join(SCENES), help="comma-separated, or 'harder' or 'all': " + ", ".join(SCENES + HARDER))
    ap.add_argument("--modes", default="classic,fly,fly_field,eye", help="comma-separated: " + ", ".join(regions.SELECTORS))
    ap.add_argument("--contrast", type=float, default=CLIP["contrast"],
                    help="object against background, 0-255 (50); 0: the same mean brightness, only its motion gives it away")
    ap.add_argument("--target", type=int, default=CLIP["target"], help="side of the object, in pixels (64)")
    ap.add_argument("--frames", type=int, default=CLIP["frames"], help="length of a clip (90, 3 s)")
    ap.add_argument("--first-seed", type=int, default=0, help="first clip (0); 0-9 were never used to choose or train anything")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--out", type=Path, default=Path("regions_out"))
    ap.add_argument("--overlay", action="store_true", help="also a video per scene")
    ap.add_argument("--save-clips", action="store_true", help="also the frames, as .npy (20 MB a clip)")
    ap.add_argument("--video", help="only the overlay, on this video; one frame in is one frame of 1/30 s")
    args = ap.parse_args()
    across, down = map(int, args.grid.lower().split("x"))
    config = regions.Config(across, down, args.budget, args.window, args.camera)
    if min(across, down, args.window, args.seeds) < 1 or not 1 <= args.budget <= across * down:
        ap.error("grid, window and seeds must be positive, and the budget at most the number of cells")
    scenes = {"harder": HARDER, "all": SCENES + HARDER}.get(args.scenes) or tuple(args.scenes.split(","))
    modes = tuple(args.modes.split(","))
    if set(modes) - set(regions.SELECTORS):
        ap.error(f"unknown mode in {args.modes}")
    if set(scenes) - set(SCENES + HARDER):
        ap.error(f"unknown scene in {args.scenes}")
    (args.out / "clips").mkdir(parents=True, exist_ok=True)
    if args.video:
        with av.open(args.video) as file:
            overlay(args.out / f"{Path(args.video).stem}-regions.mp4",
                    (f.to_ndarray(format="rgb24") for f in file.decode(video=0)), config, modes)
        return

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    if seeds[0] < 0 or seeds[-1] >= CALIBRATION:
        ap.error(f"seeds from {CALIBRATION} on are kept for the limits and for training")
    jobs = [("object", CALIBRATION + i, config, None, False, modes) for i in range(5)]
    jobs += [(scene, seed, config, args.out, args.save_clips, modes) for scene in scenes for seed in seeds]
    CLIP.update(contrast=args.contrast, target=args.target, frames=args.frames)
    with Pool(args.jobs, set_clip, (CLIP,)) as pool:
        seen = sorted(set(regions.column_cells(config).tolist()))
        mapping = pool.map_async(probe_cell, [(config, k) for k in seen])
        results = pool.map(run_clip, jobs, chunksize=1)
        mapping = mapping.get()
        if args.overlay:
            pool.starmap(overlay_scene, [(args.out, scene, config, modes) for scene in scenes])
    rows = [r for clip, _ in results for r in clip]
    # The limits come from the calibration clips alone.
    limits = {m: 0.5 * float(np.median([r["target_score"] for r in rows if r["mode"] == m and r["seed"] >= CALIBRATION]))
              for m in modes}
    rows = [r for r in rows if r["seed"] < CALIBRATION]
    for r in rows:
        scores = r.pop("scores", None)
        if scores is not None:
            r.update(cells_active=int((scores > limits[r["mode"]]).sum()), score_median=float(np.nanmedian(scores)),
                     score_max=float(np.nanmax(scores)))
    cpu = cpu_ms(config, modes)
    timing = lambda m: {"selector_cpu_ms": cpu[m], "detector_cpu_ms": ""}      # no detector in facet: left empty  # noqa: E731
    by_clip, by_scene = [], []
    for scene in scenes:
        for mode in ("full", *modes):
            mine = [r for r in rows if r["scene"] == scene and r["mode"] == mode]
            clips = [summarise([r for r in mine if r["seed"] == s]) for s in seeds]
            by_clip += [{"scene": scene, "seed": s, "mode": mode, **c, **timing(mode)} for s, c in zip(seeds, clips)]
            total = summarise(mine)
            if "coverage_pct" in total:
                each = [c["coverage_pct"] for c in clips]
                total.update(coverage_worst_clip=min(each), coverage_best_clip=max(each))
            by_scene.append({"scene": scene, "mode": mode, **total, **timing(mode)})
    write(args.out / "frames.csv", rows)
    write(args.out / "clips.csv", by_clip)
    write(args.out / "scenes.csv", by_scene)
    write(args.out / "camera_cells.csv", [c for _, cells in results for c in cells])
    right = sum(a == b for a, b in mapping)
    (args.out / "config.json").write_text(json.dumps({
        "selector": asdict(config), "clip": CLIP, "seeds": list(seeds), "warmup_frames": WARMUP, "lost_below": LOST,
        "calibration_seeds": [CALIBRATION + i for i in range(5)], "active_limits": limits,
        "columns_per_cell": np.bincount(regions.column_cells(config), minlength=across * down).tolist(),
        "mapping_check": mapping}, indent=1), encoding="utf-8")

    print(f"mapping check on the real network: {right} of {len(mapping)} probed cells are the most active one")
    print(f"{'scene':17}{'mode':11}{'pixels':>8}{'coverage':>10}{'(clips)':>10}{'lost':>12}{'chosen':>8}{'active':>8}{'CPU ms':>8}")
    for s in by_scene:
        text = lambda key, form: format(s[key], form) if s.get(key, "") != "" else "-"      # noqa: E731
        span = f"{s['coverage_worst_clip']:.0f}-{s['coverage_best_clip']:.0f}" if "coverage_worst_clip" in s else "-"
        lost = f"{s['lost_frames']}/{s['frames']}" if "lost_frames" in s else "-"
        print(f"{s['scene']:17}{s['mode']:11}{text('pixels_pct', '.1f'):>7}%{text('coverage_pct', '.1f'):>9}%{span:>10}{lost:>12}"
              f"{text('cells_selected', '.1f'):>8}{text('cells_active', '.1f'):>8}{text('selector_cpu_ms', '.1f'):>8}")
    print(f"CSV files in {args.out}")


if __name__ == "__main__":
    main()
