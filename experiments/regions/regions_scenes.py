"""Made-up webcam scenes for regions_train.py (experimental): a room, somebody swaying in it, and an arm that brings a
large object to the camera or across the view, with motion blur, noise and automatic exposure. No photograph is used,
unless a folder with DAVIS 2017 is given (davischallenge.org, CC BY-NC): then walls and objects are cut from its videos.

    python regions_scenes.py out.jpg [DAVIS]  # a sheet of examples, to look at
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

SIDE, FPS, FRAMES, PAD = 480, 30, 120, 110
SHUTTER = (0.0, 0.3, 0.6)                    # parts of a frame's time averaged for the motion blur


def texture(rng, h, w, sizes=(3, 10, 30)):
    out = sum(t / t.std() for t in (gaussian_filter(rng.normal(size=(h, w)), s) for s in sizes))
    return (out - out.mean()) / out.std()


def room(rng):
    """A wall, plain two times out of three, with frames and furniture on it."""
    n = SIDE + 2 * PAD
    y, x = np.mgrid[:n, :n] / n - 0.5
    wall = rng.uniform(90, 215) + rng.uniform(-50, 50) * x + rng.uniform(-50, 50) * y
    wall += (rng.uniform(0, 4) if rng.random() < 0.67 else rng.uniform(10, 28)) * texture(rng, n, n)
    picture = Image.fromarray(np.clip(wall, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    for _ in range(rng.integers(0, 7)):
        w, h = rng.integers(40, 260, 2)
        left, top = rng.integers(-40, n - 40, 2)
        draw.rectangle((left, top, left + w, top + h), fill=int(rng.integers(10, 240)))
        if min(w, h) > 60 and rng.random() < 0.7:
            inside = np.clip(rng.uniform(50, 200) + 45 * texture(rng, h - 24, w - 24, (2, 6, 20)), 0, 255).astype(np.uint8)
            picture.paste(Image.fromarray(inside), (int(left) + 12, int(top) + 12))
    return np.asarray(picture.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 3))), np.float32)


def thing(rng):
    """An object of 256 pixels: outline, brightness, print. (picture, mask), both L."""
    n, kind = 256, rng.choice(["box", "round", "bottle", "bunch", "frame"], p=[0.35, 0.2, 0.2, 0.15, 0.1])
    mask = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(mask)
    a, b = rng.uniform(0.45, 1, 2) * n / 2
    if kind == "box":
        draw.rounded_rectangle((n / 2 - a, n / 2 - b, n / 2 + a - 1, n / 2 + b - 1), rng.uniform(0, 30), fill=255)
    elif kind == "round":
        draw.ellipse((n / 2 - a, n / 2 - a * rng.uniform(0.8, 1), n / 2 + a - 1, n / 2 + a - 1), fill=255)
    elif kind == "bottle":
        w = rng.uniform(40, 75)
        draw.rounded_rectangle((n / 2 - w, 70, n / 2 + w, n - 1), 25, fill=255)
        draw.rectangle((n / 2 - w / 3, 15, n / 2 + w / 3, 90), fill=255)
    elif kind == "bunch":
        for _ in range(rng.integers(5, 10)):
            x, y = n / 2 + rng.uniform(-60, 60), rng.uniform(10, 120)
            draw.line((x, y, x + rng.uniform(-60, 60), y + rng.uniform(60, 130)), fill=255, width=int(rng.integers(8, 26)))
    else:
        for x in (4, 134):
            draw.rounded_rectangle((x, 90, x + 116, 170), 25, outline=255, width=int(rng.integers(8, 16)))
        draw.line((112, 110, 142, 110), fill=255, width=10)
    paint = rng.uniform(20, 240) + rng.uniform(0, 30) * texture(rng, n, n)
    picture = Image.fromarray(np.clip(paint, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    for _ in range(rng.integers(0, 9)):                      # labels and lines of print
        x, y = rng.integers(20, 220, 2)
        draw.rectangle((x, y, x + rng.integers(10, 110), y + rng.integers(4, 40)), fill=int(rng.integers(0, 255)))
    return picture, mask


def davis_names(folder, part):
    """The videos of DAVIS 2017 in "train" (60) or "val" (30)."""
    return (Path(folder) / "ImageSets" / "2017" / f"{part}.txt").read_text().split()


def davis_frame(folder, name, i):
    """Frame i (it goes back and forth past the end) and the mask of the annotated objects, both L."""
    n = len(list((Path(folder) / "JPEGImages" / "480p" / name).glob("*.jpg")))
    i = i % (2 * n - 2)
    at = f"{name}/{min(i, 2 * n - 2 - i):05d}"
    mask = np.asarray(Image.open(Path(folder) / "Annotations" / "480p" / f"{at}.png")) > 0
    return Image.open(Path(folder) / "JPEGImages" / "480p" / f"{at}.jpg").convert("L"), Image.fromarray(np.uint8(255 * mask))


def davis_room(rng, folder, names):
    """A still picture from a video, as the wall."""
    n = SIDE + 2 * PAD
    picture, _ = davis_frame(folder, rng.choice(names), int(rng.integers(40)))
    zoom = n / picture.height * rng.uniform(1, 1.3)
    picture = picture.resize((int(picture.width * zoom), int(picture.height * zoom)), Image.BICUBIC)
    left, top = (int(rng.integers(0, max(k - n, 0) + 1)) for k in picture.size)
    return np.asarray(picture.crop((left, top, left + n, top + n)), np.float32)


def davis_things(rng, folder, names, count):
    """An object cut from a video, moving as it did there: count pairs (picture, mask) of 256 pixels."""
    for _ in range(50):
        name, start = rng.choice(names), int(rng.integers(40))
        box = davis_frame(folder, name, start)[1].getbbox()
        if box and min(box[2] - box[0], box[3] - box[1]) > 70:
            break
    out = []
    for i in range(count):
        picture, mask = davis_frame(folder, name, start + i)
        box = mask.getbbox() or box
        half, x, y = max(box[2] - box[0], box[3] - box[1]) / 2, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        square = tuple(int(v) for v in (x - half, y - half, x + half, y + half))
        out.append(tuple(p.crop(square).resize((256, 256), Image.BILINEAR) for p in (picture, mask)))
    return out


def davis_clip(folder, name, seed):
    """A video of DAVIS as it is, cut to a square around where its objects are: frames and masks (n, 480, 480)."""
    rng = np.random.default_rng([seed, 400])
    n = len(list((Path(folder) / "JPEGImages" / "480p" / name).glob("*.jpg")))
    pictures, masks = (np.stack([np.asarray(p) for p in q]) for q in zip(*(davis_frame(folder, name, i) for i in range(n))))
    middle = np.average(np.arange(masks.shape[2]), weights=masks.sum((0, 1), dtype=float) + 1e-9)
    left = int(np.clip(middle - SIDE / 2 + rng.uniform(-120, 120), 0, masks.shape[2] - SIDE))
    turn = slice(None, None, int(rng.choice([-1, 1])))
    return tuple(np.ascontiguousarray(q[:, :SIDE, left:left + SIDE][:, :, turn]) for q in (pictures, masks > 127))


def hand(rng, skin):
    n = 160
    mask = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((35, 60, 130, 155), fill=255)
    spread, long = rng.uniform(0.05, 0.3), rng.uniform(25, 75)
    for k in range(4):
        angle, x = (k - 1.5) * spread, 50 + 20 * k
        draw.line((x, 85, x + long * np.sin(angle), 85 - long * np.cos(angle)), fill=255, width=20)
    draw.line((45, 115, 12, 80), fill=255, width=20)
    paint = np.clip(skin + 14 * texture(rng, n, n, (4, 12)), 0, 255).astype(np.uint8)
    return Image.fromarray(paint), mask


def path(rng, times):
    """(x, y, size) of the object at each time: two or three gestures with rests in between. Size 1 is its full size."""
    def outside():
        side, along = rng.integers(4), rng.uniform(80, 400)
        return [(-230, along), (SIDE + 230, along), (along, -230), (along, SIDE + 230)][side]
    keys, t, at = [], rng.uniform(0, 0.4), (*outside(), rng.uniform(0.4, 0.8))
    keys.append((t, *at))
    while t < times[-1]:
        gesture = rng.choice(["approach", "cross", "hold"], p=[0.45, 0.4, 0.15])
        if gesture == "approach":
            here = (*rng.uniform(60, 420, 2), rng.uniform(0.25, 0.5))
            near = (*rng.uniform(120, 360, 2), rng.uniform(0.8, 1.6))
            for at, last in ((here, rng.uniform(0.3, 0.7)), (near, rng.uniform(0.25, 0.8)), (near, rng.uniform(0.05, 0.4)), (here, rng.uniform(0.3, 0.8))):
                t += last
                keys.append((t, *at))
        elif gesture == "cross":
            size = rng.uniform(0.4, 1.3)
            for at, last in (((*outside(), size), 0.2), ((*rng.uniform(100, 380, 2), size), rng.uniform(0.25, 0.7)), ((*outside(), size), rng.uniform(0.25, 0.7))):
                t += last
                keys.append((t, *at))
        else:
            for _ in range(rng.integers(2, 5)):
                t += rng.uniform(0.2, 0.6)
                keys.append((t, *rng.uniform(80, 400, 2), rng.uniform(0.4, 1)))
        t += rng.uniform(0, 0.5)
        keys.append((t, *keys[-1][1:]))
    when, value = np.array([k[0] for k in keys]), np.array([k[1:] for k in keys])
    k = np.clip(np.searchsorted(when, times, side="right") - 1, 0, len(keys) - 2)
    part = np.clip((times - when[k]) / np.maximum(when[k + 1] - when[k], 1e-6), 0, 1)[:, None]
    return value[k] + (value[k + 1] - value[k]) * part * part * (3 - 2 * part)


def paste(picture, mask, part, middle, size, angle):
    """Put a patch (picture, its mask) on the picture and on the mask of the object."""
    size = max(int(size), 4)
    image, shape = (p.resize((size, size), Image.BILINEAR).rotate(angle, Image.BILINEAR, expand=True) for p in part)
    at = int(middle[0] - image.width / 2), int(middle[1] - image.height / 2)
    picture.paste(image, at, shape)
    mask.paste(255, at, shape)


def make_scene(seed, davis=None, names=()):
    """Frames (n, 480, 480) uint8; masks (n, 480, 480) bool of object and hand; the camera's path (n, 2)."""
    rng = np.random.default_rng([seed, 300])
    t = (np.arange(FRAMES)[:, None] + np.array(SHUTTER)).ravel() / FPS
    wall, moves = davis_room(rng, davis, names) if davis else room(rng), rng.random() < 0.35
    wave = lambda top, low, high: rng.uniform(0, top) * np.sin(2 * np.pi * rng.uniform(low, high) * t + rng.uniform(0, 6.3))      # noqa: E731
    camera = np.stack([wave(80, 0.1, 0.5) + wave(4, 1, 4), wave(25, 0.1, 0.5) + wave(4, 1, 4)], 1) if moves else np.zeros((len(t), 2))
    sway = np.stack([wave(20, 0.1, 0.6), wave(8, 0.1, 0.6)], 1) - camera
    where, somebody = path(rng, t), rng.random() < 0.8
    cloth, skin = rng.uniform(10, 200), rng.uniform(90, 210)
    chest, width = np.array([rng.uniform(60, 480), rng.uniform(100, 230)]), rng.uniform(110, 200)
    shoulder = chest + (rng.choice([-1, 1]) * width * 0.8, 50) if somebody else np.array(rng.choice([(-60, 240), (540, 240), (240, 560)]), float)
    head = np.clip(rng.uniform(60, 180) + 35 * texture(rng, 170, 130, (2, 5, 15)), 0, 255).astype(np.uint8)
    face = Image.new("L", (130, 170), 0)
    ImageDraw.Draw(face).ellipse((0, 0, 129, 169), fill=255)
    items = davis_things(rng, davis, names, FRAMES) if davis else [thing(rng)] * FRAMES
    palm = hand(rng, skin)
    full, grip, bend = np.exp(rng.uniform(np.log(110), np.log(520))), rng.uniform(0.2, 0.5), rng.uniform(-0.35, 0.35)
    turn, spin = rng.uniform(0, 360), wave(25, 0.2, 1.5)
    bare, empty = rng.random() < 0.6, rng.random() < 0.15           # bare forearm; the hand alone
    frames, masks, gain = [], [], 1.0
    noise, exposure = rng.uniform(1.5, 5), rng.uniform(0, 0.8)
    usual = float(wall.mean())
    y, x = np.mgrid[:SIDE, :SIDE] + PAD
    for i in range(FRAMES):
        light, seen = 0, 0
        for k in range(i * len(SHUTTER), (i + 1) * len(SHUTTER)):
            if moves:
                back = map_coordinates(wall, [y + camera[k, 1], x + camera[k, 0]], order=1, mode="nearest")
            else:
                back = wall[PAD:-PAD, PAD:-PAD]
            picture, mask = Image.fromarray(back.astype(np.uint8)), Image.new("L", (SIDE, SIDE), 0)
            draw = ImageDraw.Draw(picture)
            if somebody:
                cx, cy = chest + sway[k]
                draw.rounded_rectangle((cx - width, cy, cx + width, 900), 70, fill=int(cloth))
                picture.paste(Image.fromarray(head), (int(cx - 65), int(cy - 150)), face)
            px, py, size = where[k]
            start = shoulder + sway[k]
            lean = np.array([px, py]) - start
            far = np.hypot(*lean) + 1e-6
            wrist = np.array([px, py]) - lean / far * full * size * grip
            elbow = (start + wrist) / 2 + bend * far * np.array([-lean[1], lean[0]]) / far
            thick = 40 + 45 * size
            for a, b, wide, paint in ((start, elbow, 95, cloth * 0.9), (elbow, wrist, thick, skin * 0.92 if bare else cloth * 0.8)):
                draw.line((*a, *b), fill=int(paint), width=int(wide))
                draw.ellipse((b[0] - wide / 2, b[1] - wide / 2, b[0] + wide / 2, b[1] + wide / 2), fill=int(paint))
            aim = float(np.degrees(np.arctan2(-lean[1], lean[0]))) - 90
            if not empty:
                paste(picture, mask, items[i], (px, py), full * size, turn + spin[k])
            paste(picture, mask, palm, (px, py) if empty else wrist, (260 if empty else 130) * size + 25, aim)
            light = light + np.asarray(picture, np.float32) / len(SHUTTER)
            seen = seen + np.asarray(mask, np.float32) / len(SHUTTER) / 255
        gain += 0.15 * ((usual / max(light.mean(), 15)) ** exposure - gain)
        frames.append(np.clip(light * gain + noise * rng.standard_normal(light.shape, np.float32), 0, 255).astype(np.uint8))
        masks.append(seen > 0.5)
    return np.stack(frames), np.stack(masks), camera[::len(SHUTTER)]


if __name__ == "__main__":
    sheet = Image.new("L", (6 * 240, 4 * 240))
    folder = sys.argv[2] if len(sys.argv) > 2 else None      # DAVIS
    names = davis_names(folder, "train") if folder else ()
    for row in range(4):
        frames, masks, _ = make_scene(row, folder, names)
        for column in range(6):
            i = 15 + 17 * column
            edge = masks[i] ^ np.asarray(Image.fromarray(masks[i]).filter(ImageFilter.MinFilter(7)))
            sheet.paste(Image.fromarray(np.where(edge, 255, frames[i]).astype(np.uint8)).resize((240, 240)), (240 * column, 240 * row))
    sheet.save(sys.argv[1])
