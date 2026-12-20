"""facet: a fly's eye watching your webcam, in the terminal.

The fly is FlyVis model 0 (fly.py and fly_stream.py, on the GPU when PyTorch
has CUDA), seeing the webcam through its 721 ommatidia. Two of its pathways can
raise an alarm, each switched on or off with a key:

  passage  T4/T5, the motion detectors, rise above their rest level:
           anything moving, in any direction;
  danger   the Giant Fiber, fed by LPLC2 (our construction from FlyWire),
           crosses its threshold: something is about to hit. It takes
           priority over a passage.

On an alarm d1-2B, served by Pithos on the GPU, looks at the camera frame
cropped to what changed and says what the object is. The screen shows only
the eye (each column coloured by the direction T4/T5 see, LPLC2 cells lit
white), the three signals and the alarms.

    python facet.py                     # the eye in the terminal; keys p, d, q
    python facet.py --json              # one JSON line per alarm on stdout
    python facet.py --json --stream     # and one line of signals every 100 ms
    python facet.py --labels "cat, dog, bird"       # what d1 may answer ('other' is added)
    python facet.py --labels-file labels.txt --question "Which animal is this?"

Status and errors go to stderr, so --json output can be piped to another
program. Nothing is saved unless --save DIR is given.
"""
import argparse
import base64
import collections
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import av
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CAMERA_FPS = 30
SIDE = 480               # centre square of the 640 x 480 camera
CHUNK = 3                # camera frames per message to the fly (100 ms)
FLY_FPS = 50
BUFFER_S = 2             # camera frames kept for d1's picture
REFRACTORY_S = 1.0       # after d1 answers, before the next alarm
SETTLE_S = 0.4           # a passage is reported this long after its peak, if nothing larger follows
BASELINE_S = 10          # T4/T5 rest level: 20th percentile over this window
CHANGE = 40              # pixel change (0-255) that counts when cropping around the object
MIN_CROP = 160
SPACING_DEG = 13 * 150 / 403   # distance between neighbouring columns, as BoxEye samples them
FLOW_NOISE, FLOW_FULL = 0.3, 2.0   # T4/T5 vector length: still scene up to ~0.3, movements 2-3
LPLC2_FULL = 0.04
LPLC2_ACTIVE = LPLC2_FULL / 16
SUBTYPE_NOISE, SUBTYPE_FULL = 0.08, 0.5   # T4/T5 subtype activity: still scene up to ~0.07, movements 0.4-0.7
LABELS = {
    "hand": "A hand", "face": "A face or a head", "phone": "A mobile phone", "book": "A book or a notebook",
    "cup": "A cup, mug or bottle", "ball": "A ball", "paper": "A sheet of paper", "toy": "A toy", "keys": "Keys",
    "glasses": "Glasses", "remote": "A remote control", "food": "Food or fruit", "animal": "An animal",
    "clothing": "Clothing or fabric", "other": "Something else",
}
QUESTION = "What is the main object closest to the camera in this picture?"
FLY_ERROR_LINES = 12     # lines of a crashed child's output shown in the error
PITHOS_LOG = HERE / ".cache" / "pithos.log"


def read_labels(args):
    """d1 picks one of these answers; from --labels "cat, dog, a red ball" or --labels-file (one per line,
    optionally "name: what it means", '#' for comments). The name is what facet prints and logs; the
    meaning, when given, is what d1 reads."""
    if args.labels_file:
        lines = Path(args.labels_file).read_text(encoding="utf-8").splitlines()
    elif args.labels:
        lines = args.labels.split(",")
    else:
        return dict(LABELS)
    labels = {}
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, _, meaning = line.partition(":")
        labels[name.strip()] = meaning.strip() or name.strip()
    if len(labels) < 2:
        sys.exit("facet: give d1 at least two labels to choose from")
    if args.other and "other" not in labels:
        labels["other"] = "Something else"
    return labels


def log(message):
    print(f"facet: {message}", file=sys.stderr, flush=True)


def tail(path, lines=FLY_ERROR_LINES):
    """The last lines of a log file, indented for an error message; empty if there are none."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-lines:]
    except OSError:
        return ""
    return (":\n  " + "\n  ".join(text) + f"\n  (full log: {path})") if text else ""


class Trigger:
    """Crossing `threshold` arms an event; it fires with its peak once `settle` seconds pass without a new
    maximum (0: as soon as the signal falls)."""

    def __init__(self, threshold, settle=0.0):
        self.threshold, self.settle = threshold, settle
        self.armed, self.peak = True, None

    def step(self, t, v):
        if self.armed:
            if v >= self.threshold:
                self.armed, self.peak = False, (t, v)
            return None
        if self.peak is None:
            return None
        if v >= self.peak[1]:
            self.peak = (t, v)
            return None
        if t - self.peak[0] < self.settle:
            return None
        event, self.peak = self.peak, None
        return event

    def rearm(self):
        self.armed, self.peak = True, None


def crop(now, before):
    """The square around what changed between two frames, so d1 sees the object rather than the room."""
    diff = np.abs(now.astype(np.int16) - before.astype(np.int16)).max(-1) > CHANGE
    if diff.mean() < 0.005:
        return Image.fromarray(now)
    rows, cols = np.flatnonzero(diff.any(1)), np.flatnonzero(diff.any(0))
    cy, cx = (rows[0] + rows[-1]) / 2, (cols[0] + cols[-1]) / 2
    side = int(np.clip(1.2 * max(rows[-1] - rows[0], cols[-1] - cols[0]), MIN_CROP, SIDE))
    top = int(np.clip(cy - side / 2, 0, SIDE - side))
    left = int(np.clip(cx - side / 2, 0, SIDE - side))
    return Image.fromarray(now[top:top + side, left:left + side])


def square(rgb):
    """The centre square of a camera frame, SIDE x SIDE: the fly reads exactly CHUNK * SIDE * SIDE bytes per
    chunk, so a 1280 x 720 or 1920 x 1080 camera must give the same picture size as a 640 x 480 one."""
    h, w = rgb.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    rgb = rgb[top:top + s, left:left + s]
    if s != SIDE:
        rgb = np.asarray(Image.fromarray(rgb).resize((SIDE, SIDE), Image.BILINEAR))
    return np.ascontiguousarray(rgb)


def list_cameras():
    """The DirectShow video devices, by name, as FFmpeg lists them; empty if it cannot tell."""
    import av.logging
    level = av.logging.get_level()
    av.logging.set_level(av.logging.INFO)
    try:
        with av.logging.Capture() as messages:
            try:
                av.open("dummy", format="dshow", options={"list_devices": "true"}).close()
            except (av.error.FFmpegError, OSError, ValueError):
                pass              # FFmpeg lists the devices and then fails to open "dummy": expected
    finally:
        av.logging.set_level(level)
    return parse_cameras(message for _, _, message in messages)


def parse_cameras(lines):
    """Video device names from FFmpeg's dshow listing: lines like '"HD Webcam" (video)', or, in older
    FFmpeg, the names that follow 'DirectShow video devices' until the audio section."""
    names, section = [], None
    for line in lines:
        line = line.strip()
        if "DirectShow video devices" in line:
            section = "video"
        elif "DirectShow audio devices" in line:
            section = "audio"
        match = re.match(r'^"(.+)"(?:\s*\((video|audio|none)\))?', line)
        if match and (match[2] == "video" or (match[2] is None and section == "video")):
            if match[1] not in names:
                names.append(match[1])
    return names


class Facet:
    def __init__(self, args):
        self.args = args
        self.questions = {"what": {"type": "choice", "instructions": args.question, "criteria": read_labels(args)}}
        self.use = {"passage": not args.no_passage, "danger": not args.no_danger}
        self.danger, self.passage = Trigger(args.threshold), Trigger(args.passage, SETTLE_S)
        self.frames = collections.deque(maxlen=BUFFER_S * CAMERA_FPS)   # (index, rgb)
        self.captured = 0
        self.to_fly = queue.Queue()
        self.jobs = queue.Queue(maxsize=1)
        self.sent = collections.deque()   # first camera frame of each chunk sent to the fly
        self.rest = collections.deque(maxlen=BASELINE_S * FLY_FPS)
        self.recent_gf = collections.deque(maxlen=FLY_FPS // 2)
        self.signals = collections.deque(maxlen=30)     # per chunk, 3 s: (passage excess, LPLC2 max, GF max)
        self.alarms = collections.deque(maxlen=8)
        self.banner = None                # the last alarm, shown under the eye: {kind, since, what}
        self.layout = self.flow = self.cells = self.subtypes = None
        self.field = None                 # whole-field flow: translation, expansion, rotation; and the LPLC2 hotspot
        self.gf_history = collections.deque(maxlen=2 * FLY_FPS)   # (t, Giant Fiber), for the rise time
        self.phase = "loading d1"
        self.fly_on = self.thinking = False
        self.quiet_until = 0.0
        self.offered = self.skipped = 0
        self.version = 0                  # bumped on every chunk, so the screen redraws only on news
        self.chunk = {}
        self.processes = []
        self.error = None
        self.fly_errors = collections.deque(maxlen=FLY_ERROR_LINES)   # the fly's last stderr lines, for a crash report
        self.stop = threading.Event()

    # -- processes ----------------------------------------------------------
    def start(self):
        threading.Thread(target=self._d1, daemon=True).start()   # starts the fly once d1 is ready
        threading.Thread(target=self._capture, daemon=True).start()

    def close(self):
        self.stop.set()
        for process in self.processes:
            process.kill()

    def _fail(self, message):
        if self.stop.is_set():        # already closing: a child that dies now was killed by us
            return
        self.error = message
        log(message)
        self.close()

    def _pithos_url(self):
        return f"http://127.0.0.1:{self.args.port}"

    def _d1(self):
        try:                              # a Pithos already serving d1 on the port is reused
            urllib.request.urlopen(self._pithos_url() + "/health", timeout=2)
        except OSError:
            missing = [p for p in (self.args.model, self.args.mmproj) if not Path(p).exists()]
            if missing:
                self._fail("d1 is missing: " + ", ".join(missing) + " (see README, step 3)")
                return
            PITHOS_LOG.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(PITHOS_LOG, "wb") as out:   # Pithos's own messages, read back if it fails
                    self.processes.append(subprocess.Popen(
                        [self.args.pithos, "-m", self.args.model, "--mmproj", self.args.mmproj,
                         "--server", "--port", str(self.args.port)], stdout=out, stderr=subprocess.STDOUT))
            except OSError:
                self._fail(f"cannot start Pithos ('{self.args.pithos}'): set --pithos or FACET_PITHOS (README, step 4)")
                return
        while not self.stop.is_set():
            try:
                urllib.request.urlopen(self._pithos_url() + "/health", timeout=2)
                break
            except OSError:
                if self.processes and self.processes[-1].poll() is not None:
                    self._fail(f"Pithos stopped while loading d1 (exit code {self.processes[-1].returncode})"
                               + tail(PITHOS_LOG))
                    return
                time.sleep(0.5)
        self.phase = "starting the fly"
        self._start_fly()
        while not self.stop.is_set():
            self._answer(*self.jobs.get())

    def _answer(self, kind, t, peak, picture, fly):
        out = io.BytesIO()
        picture.resize((256, 256)).save(out, "JPEG", quality=92)
        image = "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()
        request = urllib.request.Request(self._pithos_url() + "/v1/systemone", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"images": [image], "questions": self.questions}).encode())
        start = time.perf_counter()
        try:
            answer = json.loads(urllib.request.urlopen(request, timeout=60).read())["answers"]["what"]
        except (OSError, KeyError, ValueError) as error:
            log(f"d1 did not answer: {error}")
            answer = None
        took = time.perf_counter() - start
        stamp = datetime.now().isoformat(timespec="seconds")
        event = {"time": stamp, "kind": kind, "signal": round(float(peak), 4), "camera_s": round(t, 2), "fly": fly}
        if answer:
            ranked = sorted(answer["probabilities"].items(), key=lambda kv: -kv[1])
            event["d1"] = {"label": answer["choice"], "p": round(answer["confidence"], 3),
                           "top": [[k, round(p, 3)] for k, p in ranked[:3]]}
        event["latency_s"] = round(took, 2)
        self.alarms.appendleft(event)
        self.banner = {"kind": kind, "since": time.time(),
                       "what": f"{event['d1']['label']} {event['d1']['p']:.0%}" if answer else "no answer"}
        if self.args.json:
            print(json.dumps(event), flush=True)
        if self.args.log:
            with open(self.args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
        if self.args.save:
            Path(self.args.save).mkdir(parents=True, exist_ok=True)
            label = event.get("d1", {}).get("label", "unknown")
            picture.save(Path(self.args.save) / f"{stamp.replace(':', '')}-{kind}-{label}.jpg", quality=90)
        self.quiet_until = max(t, self.captured / CAMERA_FPS) + REFRACTORY_S
        self.danger.rearm()
        self.passage.rearm()
        self.thinking = False

    def _start_fly(self):
        fly = subprocess.Popen([self.args.fly_python, str(HERE / "fly_stream.py"), "--serve"], cwd=HERE,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.processes.append(fly)
        threading.Thread(target=self._feed, args=(fly,), daemon=True).start()
        threading.Thread(target=self._read, args=(fly,), daemon=True).start()
        threading.Thread(target=self._errors, args=(fly,), daemon=True).start()

    def _errors(self, fly):
        """Keep the fly's last stderr lines (PyTorch, FlyVis), so a crash can say why. Reading them also keeps
        the pipe from filling up and blocking the fly."""
        for line in fly.stderr:
            text = line.decode(errors="replace").rstrip()
            if text:
                self.fly_errors.append(text)

    def _feed(self, fly):
        try:
            while not self.stop.is_set():
                fly.stdin.write(self.to_fly.get())
                fly.stdin.flush()
        except OSError:
            return

    # -- the fly's output ---------------------------------------------------
    def _read(self, fly):
        for line in fly.stdout:
            text = line.decode().strip()
            head, _, rest = text.partition(" ")
            if text == "ready":
                self.fly_on, self.phase = True, "watching"
            elif head == "layout":
                self.layout = json.loads(rest)
                xy = np.array(self.layout["xy"], np.float32)
                self.radial = xy / np.maximum(np.hypot(xy[:, 0], xy[:, 1]), 1e-6)[:, None]
                self.tangential = np.stack([-self.radial[:, 1], self.radial[:, 0]], 1)
            elif head == "flow":
                self.flow = np.array(rest.split(), np.float32).reshape(-1, 2)
            elif head == "subtypes":
                self.subtypes = np.array(rest.split(), np.float32)
            elif head == "lplc2":
                self.cells = np.array(rest.split(), np.float32)
                self._chunk_done()
            elif head == "motion":
                for j, v in enumerate(rest.split()):
                    self._motion(self.chunk["start"] + j / FLY_FPS, float(v))
            else:
                try:
                    values = [float(v) for v in text.split()]
                except ValueError:
                    continue      # a library's message
                if not values or not self.sent:
                    continue      # a line of numbers that is not a Giant Fiber trace
                self.chunk = {"start": self.sent.popleft() / CAMERA_FPS, "passage": 0.0, "gf": max(values)}
                for j, v in enumerate(values):
                    self._giant_fiber(self.chunk["start"] + j / FLY_FPS, v)
        # stdout closed: the fly has exited. Unless we are quitting, that is a crash.
        code = fly.wait()
        time.sleep(0.2)           # let _errors collect the last lines
        why = "\n  ".join(self.fly_errors)
        self._fail(f"the fly stopped (exit code {code})" + (f":\n  {why}" if why else "")
                   + ("" if self.fly_on else "\n  (before it was ready: check that setup.ps1 completed, README step 1)"))

    def _motion(self, t, m):
        self.rest.append(m)
        excess = m - np.percentile(self.rest, 20)
        self.chunk["passage"] = max(self.chunk["passage"], excess)
        if t < self.quiet_until or not self.danger.armed or not self.use["passage"]:
            return                # a danger alarm under way has priority
        event = self.passage.step(t, excess)
        if event and max(self.recent_gf, default=0.0) < self.args.threshold / 2:
            self._alarm("passage", *event)

    def _giant_fiber(self, t, v):
        self.recent_gf.append(v)
        self.gf_history.append((t, v))
        if t < self.quiet_until or not self.use["danger"]:
            return
        event = self.danger.step(t, v)
        if event:
            self._alarm("danger", *event)

    def _chunk_done(self):
        self.signals.append((self.chunk["passage"], float(self.cells.max()), self.chunk["gf"]))
        self.field = self._field()
        self.version += 1
        if self.args.json and self.args.stream:
            print(json.dumps({"camera_s": round(self.chunk["start"], 2), "passage": round(self.chunk["passage"], 4),
                              "giant_fiber": round(self.chunk["gf"], 4), **self.snapshot()}), flush=True)

    def _field(self):
        """Whole-field flow over the 721 columns, as wide-field cells would sum it: mean translation, and the
        mean outward (expansion) and anticlockwise (rotation) components about the centre of the eye. An
        object passing off-centre also gives some expansion; LPLC2 is the local expansion detector."""
        if self.flow is None or self.layout is None:
            return None
        tx, ty = self.flow.mean(0)
        active = self.cells > LPLC2_ACTIVE
        hotspot = None
        if active.any():
            x, y = self.layout["xy"][self.layout["lplc2"][int(self.cells.argmax())]]
            hotspot = {"azimuth_deg": round(x, 1), "elevation_deg": round(y, 1)}
        return {"translation": [round(float(tx), 3), round(float(ty), 3)],
                "expansion": round(float((self.flow * self.radial).sum(1).mean()), 3),
                "rotation": round(float((self.flow * self.tangential).sum(1).mean()), 3),
                "lplc2_active": int(active.sum()), "lplc2_hotspot": hotspot}

    def snapshot(self):
        """The fly's state now: T4/T5 by subtype (T4 sees brightening edges, ON; T5 darkening, OFF), the
        whole field and LPLC2."""
        if self.subtypes is None or self.field is None:
            return {}
        names = self.layout["subtypes"]
        total = float(self.subtypes.sum())
        return {"t4t5": {n: round(float(v), 4) for n, v in zip(names, self.subtypes)},
                "on_share": round(float(self.subtypes[:4].sum()) / total, 3) if total > 0 else None,
                **self.field}

    def _rise_ms(self, t_peak):
        """Time the Giant Fiber took to climb from a tenth of the threshold to its peak."""
        low = [t for t, v in self.gf_history if t <= t_peak and v < self.args.threshold / 10]
        return round(1000 * (t_peak - low[-1])) if low else None

    def _alarm(self, kind, t, peak):
        at = int(t * CAMERA_FPS)
        now = [rgb for i, rgb in self.frames if i <= at]
        before = [rgb for i, rgb in self.frames if i <= at - CAMERA_FPS]
        if not now:
            return
        fly = self.snapshot()
        if kind == "danger":
            fly["giant_fiber_rise_ms"] = self._rise_ms(t)
        try:
            self.jobs.put_nowait((kind, t, peak, crop(now[-1], before[-1] if before else now[0]), fly))
            self.thinking = True
            self.banner = {"kind": kind, "since": time.time(), "what": None}
        except queue.Full:
            pass

    # -- the camera ---------------------------------------------------------
    def _capture(self):
        name = self.args.camera
        if name is None:
            found = list_cameras()
            if not found:
                self._fail("no camera found; name one with --camera (python facet.py --list-cameras)")
                return
            name = found[0]
            log(f"camera: {name}" + (f" (others: {', '.join(found[1:])}; choose with --camera)" if found[1:] else ""))
        camera = None
        # 640 x 480 first, as the fly was tuned on it; then whatever the camera offers, squared below.
        for options in ({"framerate": str(CAMERA_FPS), "video_size": "640x480"}, {"framerate": str(CAMERA_FPS)}, {}):
            try:
                camera = av.open(f"video={name}", format="dshow", options=options)
                break
            except av.error.FFmpegError as error:
                last = error
        if camera is None:
            found = list_cameras()
            self._fail(f"cannot open the camera '{name}': {last}"
                       + (f"\n  cameras found: {', '.join(found)}" if found else ""))
            return
        gray = []
        weights = np.array([0.299, 0.587, 0.114], np.float32)
        for frame in camera.decode(video=0):
            if self.stop.is_set():
                break
            rgb = square(frame.to_ndarray(format="rgb24"))
            self.frames.append((self.captured, rgb))
            self.captured += 1
            gray.append((rgb @ weights).astype(np.uint8))
            if len(gray) == CHUNK:
                # While d1 looks the fly closes its eyes; when it is still busy, this 100 ms is skipped,
                # so it never falls behind the camera.
                if self.fly_on and not self.thinking:
                    if self.to_fly.qsize():
                        self.skipped += 1
                    else:
                        self.sent.append(self.captured - CHUNK)
                        self.to_fly.put(np.stack(gray).tobytes())
                    self.offered += 1
                gray = []
        camera.close()


# -- the terminal -----------------------------------------------------------
BLOCKS = "▁▂▃▄▅▆▇█"
PANEL_WIDTH = 58                       # characters the side panel needs
GAP = 6                                # between the eye and the panel
BLACK = "\x1b[0;48;2;0;0;0m"           # every reset returns to a black background, whatever the terminal theme
RESET, DIM, BOLD = BLACK, "\x1b[2m", "\x1b[1m"
RED, CYAN, YELLOW, GREEN, GREY = "\x1b[38;5;203m", "\x1b[38;5;81m", "\x1b[38;5;221m", "\x1b[38;5;78m", "\x1b[38;5;244m"


def hue_rgb(hue, value):
    """HSV with full saturation to RGB, hue in degrees, value 0-1."""
    h = (hue % 360) / 60
    x = 1 - abs(h % 2 - 1)
    r, g, b = [(1, x, 0), (x, 1, 0), (0, 1, x), (0, x, 1), (x, 0, 1), (1, 0, x)][int(h) % 6]
    return r * value, g * value, b * value


class Screen:
    """The eye as half-block characters, one pixel per column of the compound eye.

    Small (default): each column is one character wide and one half-block tall, 31 x 16 characters;
    rows of the hexagonal lattice that sit half a step apart share a pixel row. Large: two characters
    wide and two half-blocks tall, 62 x 31, so neighbouring columns keep their half-step offset."""

    BASE = (28, 33, 44)

    def __init__(self, layout, large=False):
        xy = np.array(layout["xy"])
        v = np.rint(xy[:, 0] / SPACING_DEG).astype(int)
        k = np.rint(-2 * xy[:, 1] / SPACING_DEG).astype(int)     # half steps down: 2u + v
        v, k = v - v.min(), k - k.min()
        self.large = large
        self.v, self.k = (v, k) if large else (v, k // 2)
        self.width = self.v.max() + 1
        self.height = self.k.max() + (2 if large else 1)        # half-block rows
        self.cell = 2 if large else 1                           # characters per pixel
        self.lplc2 = np.array(layout["lplc2"])

    def eye(self, flow, cells):
        pixels = np.full((self.height + self.height % 2, self.width, 3), -1, np.int16)
        colours = np.tile(np.array(self.BASE, np.float32), (len(self.v), 1))
        if flow is not None:
            length = np.hypot(flow[:, 0], flow[:, 1])
            level = np.clip((length - FLOW_NOISE) / (FLOW_FULL - FLOW_NOISE), 0, 1)
            hue = np.degrees(np.arctan2(flow[:, 1], flow[:, 0]))
            for i in np.flatnonzero(level > 0):
                lit = np.array(hue_rgb(hue[i], 0.35 + 0.65 * level[i])) * 255
                colours[i] = colours[i] * (1 - level[i]) + lit * level[i]
        if cells is not None:
            glow = np.sqrt(np.clip(cells / LPLC2_FULL, 0, 1))
            for col, g in zip(self.lplc2, glow):
                base = 70 if g < 0.05 else 70 + 185 * g          # LPLC2 centres always faintly visible
                colours[col] = np.maximum(colours[col], base)
        rgb = colours.astype(np.int16)
        pixels[self.k, self.v] = rgb
        if self.large:
            pixels[self.k + 1, self.v] = rgb
        lines = []
        for r in range(0, pixels.shape[0], 2):
            parts, last = [], None
            for c in range(self.width):
                top, bottom = pixels[r, c], pixels[r + 1, c]
                if top[0] < 0 and bottom[0] < 0:
                    glyph, code = " ", BLACK
                elif bottom[0] < 0:
                    glyph, code = "▀", f"{BLACK}\x1b[38;2;{top[0]};{top[1]};{top[2]}m"
                elif top[0] < 0:
                    glyph, code = "▄", f"{BLACK}\x1b[38;2;{bottom[0]};{bottom[1]};{bottom[2]}m"
                else:
                    glyph = "▀"
                    code = f"\x1b[38;2;{top[0]};{top[1]};{top[2]};48;2;{bottom[0]};{bottom[1]};{bottom[2]}m"
                if code != last:
                    parts.append(code)
                    last = code
                parts.append(glyph * self.cell)
            lines.append("".join(parts) + RESET)
        return lines


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# The Pandora mark (pithos.svg) rendered at 13 x 12 pixels; the narrow second eye, too thin to survive the
# reduction, is carved back where the vector drawing has it (column 11, rows 3-5).
LOGO = [
    ".....#####...", "....#######..",
    "...#########.", "...########.#",
    "..#########.#", "..#########.#",
    "..######..###", ".#######..###",
    ".#######..###", "############.",
    ".##########..", "......####...",
]
LOGO_FG = "\x1b[38;2;236;236;236m"


def header(compact):
    """The Pandora mark with the lab's name, or one line when the window is short."""
    title = [f"{BOLD}Pandora Lab{RESET}", f"{BOLD}facet{RESET} {GREY}· a fly's eye, live{RESET}",
             f"{GREY}FlyVis on CUDA · d1-2B on Pithos{RESET}"]
    if compact:
        return [f"{BOLD}Pandora Lab{RESET} {GREY}·{RESET} {BOLD}facet{RESET} {GREY}· a fly's eye, live{RESET}"]
    rows = []
    for r in range(len(LOGO) // 2):
        cells = "".join("█" if top == bot == "#" else "▀" if top == "#" else "▄" if bot == "#" else " "
                        for top, bot in zip(LOGO[2 * r], LOGO[2 * r + 1]))
        text = title[r - 2] if 2 <= r < 2 + len(title) else ""
        rows.append(LOGO_FG + cells + BLACK + "   " + text)
    return rows
BANNER_S = 3.0                         # how long the last alarm stays under the eye


def centred(text, width):
    """`text` centred in `width` visible characters, on black."""
    gap = max(width - len(ANSI.sub("", text)), 0)
    return BLACK + " " * (gap // 2) + text + BLACK + " " * (gap - gap // 2)


def legend():
    """Arrows coloured as the eye colours motion in that direction (x right, y up)."""
    out = []
    for arrow, hue in (("→", 0), ("↑", 90), ("←", 180), ("↓", 270)):
        r, g, b = (int(255 * c) for c in hue_rgb(hue, 1.0))
        out.append(f"\x1b[38;2;{r};{g};{b}m{arrow}")
    return " ".join(out) + RESET


def banner(f):
    b = f.banner
    if not b or (b["what"] is not None and time.time() - b["since"] > BANNER_S):
        return ""
    colour = RED if b["kind"] == "danger" else CYAN
    return f"{BOLD}{colour}{b['kind'].upper()}{RESET} → {BOLD}{b['what'] or 'd1 looking…'}{RESET}"


def spark(values, full, threshold=None):
    out = []
    for v in values:
        level = int(np.clip(v / full, 0, 1) * (len(BLOCKS) - 1))
        colour = RED if threshold is not None and v >= threshold else GREY
        out.append(colour + BLOCKS[level])
    return "".join(out) + RESET


ARROWS = "→↗↑↖←↙↓↘"


def fit(text, width):
    return text if len(text) <= width else text[:width - 1] + "…"


def arrow(angle):
    return ARROWS[int(round(angle / 45)) % 8]


def science(f):
    """T4 (ON) and T5 (OFF) by preferred direction, the whole-field flow and where LPLC2 is most active."""
    if f.subtypes is None or f.field is None:
        return [f"{GREY}T4/T5, flow and LPLC2 appear when the fly starts{RESET}"]
    pref = f.layout["preferred"]

    def family(name, colour, idx):
        cells = []
        for i in sorted(idx, key=lambda i: pref[i] % 360):
            level = np.clip((f.subtypes[i] - SUBTYPE_NOISE) / (SUBTYPE_FULL - SUBTYPE_NOISE), 0, 1)
            cells.append(f"{arrow(pref[i])}{(colour if level > 0 else GREY)}{BLOCKS[int(level * 7)]}{RESET}")
        return f"{name} " + " ".join(cells)

    fl = f.field
    tx, ty = fl["translation"]
    size = float(np.hypot(tx, ty))
    move = f"{arrow(np.degrees(np.arctan2(ty, tx)))} {size:.2f}" if size > 0.05 else f"{GREY}still{RESET}"
    on = f.subtypes[:4].sum() / max(float(f.subtypes.sum()), 1e-9)
    spot = fl["lplc2_hotspot"]
    where = (f"az {spot['azimuth_deg']:+.0f}° el {spot['elevation_deg']:+.0f}°" if spot else f"{GREY}none{RESET}")
    return [
        family(f"{BOLD}T4{RESET} {GREY}ON {RESET}", YELLOW, range(4)) + "    "
        + family(f"{BOLD}T5{RESET} {GREY}OFF{RESET}", CYAN, range(4, 8)),
        f"{GREY}ON share{RESET} {on:.0%}   {GREY}whole field{RESET} {move}  "
        f"{GREY}exp{RESET} {fl['expansion']:+.2f}  {GREY}rot{RESET} {fl['rotation']:+.2f}",
        f"{GREY}LPLC2 hotspot{RESET} {where}",
    ]


def panel(f):
    signals = list(f.signals)
    passage, lplc2, gf = ([s[i] for s in signals] for i in range(3)) if signals else ([], [], [])
    on = lambda key: f"{GREEN}●{RESET}" if f.use[key] else f"{GREY}○{RESET}"
    skipped = f.skipped / f.offered if f.offered else 0
    phase = "d1 looking" if f.thinking else f.phase
    lines = [
        f"{GREY}status{RESET}  {phase}   {GREY}skipped{RESET} {skipped:.0%}",
        f"{GREY}keys{RESET}    [p] passage {on('passage')}  [d] danger {on('danger')}  [q] quit",
        f"{GREY}d1 picks{RESET} {fit(', '.join(f.questions['what']['criteria']), PANEL_WIDTH - 9)}",
        "",
        f"{CYAN}T4/T5 {RESET} {spark(passage, f.args.passage * 3, f.args.passage)}  "
        f"{(passage or [0])[-1]:+.3f} / {f.args.passage}",
        f"{'LPLC2':6s} {spark(lplc2, LPLC2_FULL)}  "
        f"{int((f.cells > LPLC2_ACTIVE).sum()) if f.cells is not None else 0}/37 active",
        f"{YELLOW}GF    {RESET} {spark(gf, f.args.threshold * 2, f.args.threshold)}  "
        f"{(gf or [0])[-1]:.2f} / {f.args.threshold}",
        "",
        *science(f),
        "",
    ]
    for a in list(f.alarms)[:6]:
        colour = RED if a["kind"] == "danger" else CYAN
        what = f"{a['d1']['label']} {a['d1']['p']:.0%}" if "d1" in a else "no answer"
        lines.append(f"{a['time'][11:]}  {colour}{a['kind']:7s}{RESET} {a['signal']:.3f}  → {BOLD}{what}{RESET}"
                     f" {GREY}{a['latency_s']:.1f} s{RESET}")
    return lines


def terminal(f, large=False):
    import msvcrt

    os.system("")                         # turns on ANSI escape codes in the Windows console
    # Alternate screen, no cursor, no line wrapping (a narrow window cuts lines instead of breaking the eye),
    # black background.
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[?7l" + BLACK + "\x1b[2J")
    screen, shown, last, size = None, -1, 0.0, None
    try:
        while not f.stop.is_set():
            while msvcrt.kbhit():
                key = msvcrt.getwch().lower()
                if key == "q":
                    return
                if key in "pd":
                    name = "passage" if key == "p" else "danger"
                    f.use[name] = not f.use[name]
                    f.danger.rearm()
                    f.passage.rearm()
                    shown = -1
            if screen is None and f.layout:
                screen = Screen(f.layout, large)
            columns, lines = os.get_terminal_size()
            if size != (columns, lines):  # the window was resized: clear what the old layout left
                size, shown = (columns, lines), -1
                sys.stdout.write(BLACK + "\x1b[2J")
            if (f.version != shown or time.time() - last > 0.5) and time.time() - last > 0.12:
                shown, last = f.version, time.time()
                width = max(screen.width * screen.cell if screen else 0, 26)
                eye = screen.eye(f.flow, f.cells) if screen else [f"{GREY}{f.phase}…{RESET}"]
                eye = [centred(r, width) for r in eye]
                eye += [centred("", width), centred(legend(), width), centred("", width), centred(banner(f), width)]
                side = panel(f)
                wide = columns >= width + GAP + PANEL_WIDTH
                tall = lines >= max(len(eye), len(LOGO) // 2 + 1 + len(side)) + 2 if wide \
                    else lines >= len(LOGO) // 2 + 2 + len(eye) + 1 + len(side) + 2
                head = header(compact=not tall)
                if wide:                                    # side by side, the mark on top of the panel
                    side = head + [""] + side
                    content = width + GAP + PANEL_WIDTH
                    top = (len(side) - len(eye)) // 2       # the eye centred on the panel's height
                    eye = [BLACK + " " * width] * max(top, 0) + eye
                    rows = [(eye[i] if i < len(eye) else BLACK + " " * width) + BLACK + " " * GAP
                            + (side[i] if i < len(side) else "") for i in range(max(len(eye), len(side)))]
                else:                                       # narrow window: the panel goes below the eye
                    content = max(width, PANEL_WIDTH)
                    indent = BLACK + " " * ((content - width) // 2)
                    rows = head + [""] + [indent + r for r in eye] + [""] + side
                left = BLACK + " " * max(1, (columns - content) // 2)
                rows = [left + r for r in rows]
                above = max(1, (lines - len(rows)) // 2)
                sys.stdout.write("\x1b[H" + (BLACK + "\x1b[K\n") * above
                                 + "\n".join(BLACK + r + BLACK + "\x1b[K" for r in rows) + BLACK + "\x1b[J")
                sys.stdout.flush()
            time.sleep(0.03)
    finally:
        sys.stdout.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description="A fly's eye watching your webcam; d1 says what passed by.")
    ap.add_argument("--json", action="store_true", help="no screen: one JSON line per alarm on stdout")
    ap.add_argument("--stream", action="store_true", help="with --json, also the signals every 100 ms")
    ap.add_argument("--large", action="store_true", help="a larger eye, 62 x 31 characters instead of 31 x 16")
    ap.add_argument("--no-passage", action="store_true", help="start with the passage alarm off")
    ap.add_argument("--no-danger", action="store_true", help="start with the danger alarm off")
    ap.add_argument("--threshold", type=float, default=0.8, help="Giant Fiber level for danger (default 0.8)")
    ap.add_argument("--passage", type=float, default=0.008, help="T4/T5 rise above rest for a passage (default 0.008)")
    ap.add_argument("--camera", default=None, help="DirectShow camera name (default: the first one found)")
    ap.add_argument("--list-cameras", action="store_true", help="list the cameras found and exit")
    ap.add_argument("--labels", metavar="LIST",
                    help='what d1 may answer, comma separated: --labels "cat, dog, bird" (default: 15 desk objects)')
    ap.add_argument("--labels-file", metavar="FILE",
                    help="the answers from a text file, one per line, optionally 'name: what it means'")
    ap.add_argument("--question", default=QUESTION, help=f'what d1 is asked (default: "{QUESTION}")')
    ap.add_argument("--no-other", dest="other", action="store_false",
                    help="with your labels, do not add 'other' for anything that fits none of them")
    ap.add_argument("--save", metavar="DIR", help="save each alarm's picture in DIR")
    ap.add_argument("--log", metavar="FILE", help="append each alarm as a JSON line to FILE, in any mode")
    ap.add_argument("--fly-python", default=sys.executable, help="Python that runs the fly (default: this one)")
    ap.add_argument("--pithos", default=os.environ.get("FACET_PITHOS", "pithos"),
                    help="the Pithos executable (default: $FACET_PITHOS, else pithos on the PATH)")
    ap.add_argument("--model", default=str(HERE / "models" / "d1-2B-Q4_K_M.gguf"), help="d1-2B GGUF")
    ap.add_argument("--mmproj", default=str(HERE / "models" / "mmproj-d1-2B-F16.gguf"), help="d1-2B vision projector")
    ap.add_argument("--port", type=int, default=8096, help="Pithos port (an instance already there is reused)")
    args = ap.parse_args()
    if args.list_cameras:
        found = list_cameras()
        print("\n".join(found) if found else "facet: no camera found", file=sys.stdout if found else sys.stderr)
        sys.exit(0 if found else 1)

    f = Facet(args)
    f.start()
    try:
        if args.json:
            log("loading d1 and the fly; alarms follow on stdout")
            while not f.stop.is_set():
                time.sleep(0.5)
        else:
            terminal(f, args.large)
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        if f.error:
            sys.exit(f"facet: {f.error}")


if __name__ == "__main__":
    main()
