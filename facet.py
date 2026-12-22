"""facet: a fly's eye watching your webcam, in the terminal.

The fly is FlyVis model 0 (fly.py and fly_stream.py, on the CPU),
seeing the webcam through its 721 ommatidia. Two of its pathways can
raise an alarm, each switched on or off with a key:

  passage  T4/T5, the motion detectors, rise above their rest level:
           anything moving, in any direction;
  danger   the Giant Fiber, fed by LPLC2 (our construction from FlyWire),
           crosses its threshold: something is about to hit. It takes
           priority over a passage.

The alarm is given at once, as a reflex. Then d1-2B, served by Pithos on the
GPU, looks at the camera frame cropped to what changed and says what the
object is. The screen shows only
the eye (each column coloured by the direction T4/T5 see, LPLC2 cells lit
white), the three signals and the alarms.

    python facet.py                     # the eye in the terminal; keys p, d, q
    python facet.py --json              # JSON lines on stdout: the reflex, then what it was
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
from fractions import Fraction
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
REFRACTORY_S = 1.0       # after a danger's peak, before the next danger
START_S = 1.5            # no passage before this
SLOW_FPS = 22            # below this the screen warns that the camera is slow
DARK = 32                # mean brightness (0-255) under which the passage limit rises, see passage_limit
RECORD_S = 30            # length of a --record video
PASSAGE_REST_S = 2.0     # after a passage's peak, before the next passage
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
# --fusion: what the second pass also asks d1, and how sure it must be. The three numbers are starting points,
# not measured: tune them on labelled clips.
REAL = {
    "danger": "Is a solid object really close to the camera, rather than only a shadow or a change of light?",
    "passage": "Is a solid object really in view, rather than only a shadow or a change of light?",
}
REAL_YES, REAL_NO = 0.7, 0.3
FLOW_MIN = 0.05          # whole-field translation below this: the direction is not reported to d1
CENTRE_DEG = 15          # LPLC2 hotspot within this of the axis: "centre"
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


def describe(fly, kind, close_up=True):
    """The fly's alarm in words, the `state` d1 reads with --fusion: d1 was not trained on T4/T5 or LPLC2
    values. Positions are given as words because the camera picture is stretched over the fly's 150 degrees.
    ON/OFF is used only for danger: an object crossing sideways has both a leading and a trailing edge."""
    text = ["The first picture is the whole view of the camera, the second a close-up of what changed."
            if close_up else "The picture is the whole view of the camera."]
    if kind == "danger":
        share = fly.get("on_share")
        tone = "" if share is None or 0.4 <= share <= 0.6 else "dark " if share < 0.4 else "bright "
        seen = f"something {tone}is approaching the camera fast"
        spot = fly.get("lplc2_hotspot")
        if spot:
            x, y = spot["azimuth_deg"], spot["elevation_deg"]
            across = "" if abs(x) < CENTRE_DEG else "right" if x > 0 else "left"
            along = "" if abs(y) < CENTRE_DEG else "upper" if y > 0 else "lower"
            seen += f", in the {' '.join(w for w in (along, across) if w) or 'centre'} part of the view"
    else:
        seen = "something moved across the view"
        x, y = fly.get("translation") or (0.0, 0.0)
        if np.hypot(x, y) >= FLOW_MIN:
            across, along = "right" if x > 0 else "left", "up" if y > 0 else "down"
            big = max(abs(x), abs(y))
            words = [w for w, v in ((along, y), (across, x)) if abs(v) >= big / 2]
            seen += f", towards the {across}" if words == [across] else f", moving {' and '.join(words)}"
    text.append(f"A motion sensor reports that {seen}. The sensor can be wrong: trust the picture.")
    return " ".join(text)


def verdict(blind, fused, real):
    """What the two passes say together: d1 without the fly's report (`blind` label), then with it."""
    if real <= REAL_NO:
        return "rejected"
    return "confirmed" if real >= REAL_YES and blind == fused else "uncertain"


def data_url(picture):
    out = io.BytesIO()
    picture.resize((256, 256)).save(out, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


class Trigger:
    """An alarm on one signal. `step` returns ("on", t, v) as soon as the signal crosses `threshold`, then
    ("peak", t, v) with the event's maximum once `settle` seconds pass without a new one (0: as soon as the signal
    falls). It re-arms by itself `refractory` seconds after the peak, and only once the signal is below `release`."""

    def __init__(self, threshold, settle=0.0, refractory=REFRACTORY_S, release=float("inf")):
        self.threshold, self.settle, self.refractory, self.release = threshold, settle, refractory, release
        self.rearm()

    def step(self, t, v):
        if self.peak is None and not self.armed and t >= self.ready_at and v < self.release:
            self.armed = True
        if self.armed:
            if v < self.threshold:
                return None
            self.armed, self.peak = False, (t, v)
            return ("on", t, v)
        if self.peak is None:
            return None
        if v >= self.peak[1]:
            self.peak = (t, v)
            return None
        if t - self.peak[0] < self.settle:
            return None
        event = ("peak", *self.peak)
        self.hold(self.peak[0])
        return event

    def hold(self, t):
        """Drop the event under way, if any, and stay silent for the refractory time from `t`."""
        self.armed, self.peak, self.ready_at = False, None, t + self.refractory

    def rearm(self):
        self.armed, self.peak, self.ready_at = True, None, 0.0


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
    """The video devices, by the name DirectShow opens them with: as FFmpeg lists them or, if it names none, as
    Windows does; empty if neither can tell."""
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
    return parse_cameras(message for _, _, message in messages) or windows_cameras()


def parse_cameras(messages):
    """Video device names from FFmpeg's dshow listing: '"HD Webcam" (video)', which FFmpeg logs in pieces ('"HD
    Webcam"', ' (video', ')'), or, in older FFmpeg, the names between 'DirectShow video devices' and the audio ones."""
    text = "".join(messages)
    names = re.findall(r'"([^"\n]+)"\s*\([^)"]*\bvideo\b[^)"]*\)', text)
    if not names and "DirectShow video devices" in text:
        section = text.split("DirectShow video devices", 1)[1].split("DirectShow audio devices")[0]
        names = [name for before, name in re.findall(r'(Alternative name\s*)?"([^"\n]+)"', section) if not before]
    return list(dict.fromkeys(names))


def windows_cameras():
    """The cameras that Windows reports as working."""
    script = ("[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-PnpDevice -Class Camera, Image -Status OK "
              "-ErrorAction SilentlyContinue | Sort-Object Class | ForEach-Object FriendlyName")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, timeout=20,
                             stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return list(dict.fromkeys(line.strip() for line in out.decode("utf-8", "replace").splitlines() if line.strip()))


class Recorder:
    """The first RECORD_S seconds of what the fly is shown, as a video with the times the frames really came at."""

    def __init__(self, path):
        self.path, self.start, self.last = path, None, -1
        self.file = av.open(path, "w", format="mp4")
        self.stream = self.file.add_stream("libx264", rate=CAMERA_FPS, options={"crf": "18", "preset": "veryfast"})
        codec = self.stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.time_base = SIDE, SIDE, "yuv420p", Fraction(1, 1000)

    def add(self, rgb):
        if self.file is None:
            return
        self.start = self.start or time.perf_counter()
        at = max(int((time.perf_counter() - self.start) * 1000), self.last + 1)
        if at > RECORD_S * 1000:
            self.close()
            return
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts, frame.time_base, self.last = at, Fraction(1, 1000), at
        self.file.mux(self.stream.encode(frame))

    def close(self):
        if self.file:
            self.file.mux(self.stream.encode())
            self.file.close()
            self.file = None
            log(f"recorded {self.last / 1000:.0f} s in {self.path}")


class Facet:
    def __init__(self, args):
        self.args = args
        self.questions = {"what": {"type": "choice", "instructions": args.question, "criteria": read_labels(args)}}
        self.use = {"passage": not args.no_passage, "danger": not args.no_danger}
        self.danger = Trigger(args.threshold, release=args.threshold / 2)
        self.passage = Trigger(args.passage, SETTLE_S, PASSAGE_REST_S)
        self.passage.hold(START_S - PASSAGE_REST_S)      # the camera and the fly first get used to the scene
        self.frames = collections.deque(maxlen=BUFFER_S * CAMERA_FPS)   # (index, rgb)
        self.captured = 0
        self.to_fly = queue.Queue()
        self.jobs = queue.Queue(maxsize=1)
        self.sent = collections.deque()   # first camera frame of each chunk sent to the fly
        self.rest = collections.deque(maxlen=BASELINE_S * FLY_FPS)
        self.recent_gf = collections.deque(maxlen=FLY_FPS // 2)
        self.signals = collections.deque(maxlen=150)    # per chunk, 15 s: (passage excess, LPLC2 max, GF max)
        self.alarms = collections.deque(maxlen=60)
        self.given = collections.deque(maxlen=40)       # the reflexes, newest first: an alarm d1 has yet to name
        self.count = {"danger": 0, "passage": 0}
        self.started = time.time()
        self.arrivals = collections.deque(maxlen=60)    # when the last camera frames came
        self.slow_told = False
        self.brightness = 128.0           # of the camera's picture, 0-255, over the last second or so
        self.banner = None                # the last alarm, shown under the eye: {kind, since, what}
        self.layout = self.flow = self.cells = self.subtypes = None
        self.field = None                 # whole-field flow: translation, expansion, rotation; and the LPLC2 hotspot
        self.gf_history = collections.deque(maxlen=2 * FLY_FPS)   # (t, Giant Fiber), for the rise time
        self.pending = []                 # alarms waiting for the rest of their chunk: (what, kind, t, value, id)
        self.last_id = 0                  # alarms are numbered: a reflex and its identification share the number
        self.printing = threading.Lock()  # JSON lines come from two threads
        self.states = collections.deque(maxlen=30)   # (start, snapshot) of the last chunks, 3 s
        self.phase = "loading d1"
        self.fly_on = self.thinking = False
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
            job = self.jobs.get()
            self.thinking = True
            self._answer(*job)
            self.thinking = not self.jobs.empty()

    def _ask(self, images, questions, state=None):
        """One request to d1; its answers, or None (logged) if it gave none."""
        body = {"images": [data_url(p) for p in images], "questions": questions}
        if state is not None:
            body["state"] = state
        request = urllib.request.Request(self._pithos_url() + "/v1/systemone", headers={"Content-Type": "application/json"},
                                         data=json.dumps(body).encode())
        try:
            answers = json.loads(urllib.request.urlopen(request, timeout=60).read())["answers"]
            return {name: answers[name] for name in questions}
        except (OSError, KeyError, ValueError) as error:
            log(f"d1 did not answer: {error}")
            return None

    def _fuse(self, kind, picture, whole, fly, blind):
        """The second pass of --fusion: d1 looks again, at the whole view too, knowing what the fly felt."""
        close_up = picture.size != whole.size       # crop() gives the whole frame when little changed
        state = describe(fly, kind, close_up)
        answers = self._ask([whole, picture] if close_up else [whole],
                            {**self.questions, "real": {"type": "noul", "instructions": REAL[kind]}}, state)
        try:
            what, real = answers["what"], float(answers["real"]["noul"])
            return {"verdict": verdict(blind, what["choice"], real), "real": round(real, 3),
                    "label": what["choice"], "p": round(what["confidence"], 3), "state": state}
        except (KeyError, TypeError, ValueError):   # no answer, or not the one expected
            return {"verdict": "unavailable", "state": state}

    def _answer(self, kind, t, peak, picture, whole, fly, number=0):
        start = time.perf_counter()
        answers = self._ask([picture], self.questions)
        answer = answers and answers["what"]
        fusion = self._fuse(kind, picture, whole, fly, answer["choice"]) if answer and self.args.fusion else None
        took = time.perf_counter() - start
        stamp = datetime.now().isoformat(timespec="seconds")
        event = {"event": "identified", "id": number, "time": stamp, "kind": kind, "signal": round(float(peak), 4), "camera_s": round(t, 2), "fly": fly}
        if answer:
            ranked = sorted(answer["probabilities"].items(), key=lambda kv: -kv[1])
            event["d1"] = {"label": answer["choice"], "p": round(answer["confidence"], 3),
                           "top": [[k, round(p, 3)] for k, p in ranked[:3]]}
        if fusion:
            event["fusion"] = fusion
        event["latency_s"] = round(took, 2)
        what = (f"{event['d1']['label']} {event['d1']['p']:.0%}" + (f" · {fusion['verdict']}" if fusion else "")
                if answer else "no answer")
        self._identified(event, what)
        if self.args.save:
            Path(self.args.save).mkdir(parents=True, exist_ok=True)
            label = event.get("d1", {}).get("label", "unknown")
            picture.save(Path(self.args.save) / f"{stamp.replace(':', '')}-{kind}-{label}.jpg", quality=90)

    def _identified(self, event, what):
        self.alarms.appendleft(event)
        if self.banner is None or self.banner["id"] <= event["id"]:      # a newer alarm keeps the banner
            self.banner = {"id": event["id"], "kind": event["kind"], "since": time.time(), "what": what}
        self._report(event)

    def _report(self, event):
        line = json.dumps(event)
        with self.printing:
            if self.args.json:
                print(line, flush=True)
            if self.args.log:
                with open(self.args.log, "a", encoding="utf-8") as f:
                    f.write(line + "\n")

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
                   + ("" if self.fly_on else "\n  (before it was ready: check that setup.ps1 completed, README steps 1 and 2)"))

    def _motion(self, t, m):
        self.rest.append(m)
        excess = m - np.percentile(self.rest, 20)
        self.chunk["passage"] = max(self.chunk["passage"], excess)
        if not self.danger.armed or not self.use["passage"]:
            return                # a danger alarm under way has priority
        self.passage.threshold = self.passage_limit()
        event = self.passage.step(t, excess)
        if event and event[0] == "peak" and max(self.recent_gf, default=0.0) < self.args.threshold / 2:
            # Only now is it known that nothing is approaching: the reflex and the picture for d1 go together.
            self.last_id += 1
            self.pending += [("reflex", "passage", *event[1:], self.last_id), ("look", "passage", *event[1:], self.last_id)]

    def _giant_fiber(self, t, v):
        self.recent_gf.append(v)
        self.gf_history.append((t, v))
        if not self.use["danger"]:
            return
        event = self.danger.step(t, v)
        if event and event[0] == "on":
            self.passage.hold(t)              # what is passing is what is approaching
            self.last_id += 1
            self.pending.append(("reflex", "danger", *event[1:], self.last_id))
        elif event:
            self.pending.append(("look", "danger", *event[1:], self.last_id))

    def _chunk_done(self):
        self.signals.append((self.chunk["passage"], float(self.cells.max()), self.chunk["gf"]))
        self.field = self._field()
        self.states.append((self.chunk["start"], self.snapshot()))
        alarms, self.pending = self.pending, []   # raised by this chunk's first lines, before its T4/T5 and LPLC2
        for what, *alarm in alarms:
            (self._reflex if what == "reflex" else self._look)(*alarm)
        self.version += 1
        if self.args.json and self.args.stream:
            line = json.dumps({"camera_s": round(self.chunk["start"], 2), "passage": round(self.chunk["passage"], 4),
                               "giant_fiber": round(self.chunk["gf"], 4), **self.snapshot()})
            with self.printing:
                print(line, flush=True)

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

    def _state_at(self, t):
        """The fly's state in the 100 ms that hold time `t` (an alarm's peak, up to SETTLE_S ago)."""
        held = [state for start, state in self.states if start <= t]
        return dict(held[-1]) if held else self.snapshot()

    def _rise_ms(self, t_peak):
        """Time the Giant Fiber took to climb from a tenth of the threshold to its peak."""
        low = [t for t, v in self.gf_history if t <= t_peak and v < self.args.threshold / 10]
        return round(1000 * (t_peak - low[-1])) if low else None

    def _reflex(self, kind, t, value, number):
        """The alarm itself, at once: d1 has not seen anything yet. `delay_s` is how long ago the camera saw it."""
        event = {"event": "reflex", "id": number, "time": datetime.now().isoformat(timespec="milliseconds"),
                 "kind": kind, "signal": round(float(value), 4), "camera_s": round(t, 2),
                 "delay_s": round((self.captured - t * CAMERA_FPS) / (self.fps() or CAMERA_FPS), 2),
                 "camera_fps": round(self.fps(), 1), "brightness": round(self.brightness), "fly": self._state_at(t)}
        self.given.appendleft(event)
        self.count[kind] += 1
        self.banner = {"id": number, "kind": kind, "since": time.time(), "what": None}
        self._report(event)

    def _look(self, kind, t, peak, number):
        """Hand d1 the picture at the alarm's peak. d1 takes one at a time and one more can wait; a new alarm takes
        the waiting one's place, unless that would trade a danger for a passage."""
        at = int(t * CAMERA_FPS)
        now = [rgb for i, rgb in self.frames if i <= at]
        before = [rgb for i, rgb in self.frames if i <= at - CAMERA_FPS]
        if not now:
            return
        fly = self._state_at(t)
        if kind == "danger":
            fly["giant_fiber_rise_ms"] = self._rise_ms(t)
        job = (kind, t, peak, crop(now[-1], before[-1] if before else now[0]), Image.fromarray(now[-1]), fly, number)
        left_out = None
        try:
            left_out = self.jobs.get_nowait()
            if left_out[0] == "danger" and kind == "passage":
                job, left_out = left_out, job
        except queue.Empty:
            pass
        self.jobs.put_nowait(job)             # this thread is the only one that puts: there is room
        self.thinking = True
        if left_out:
            kind, t, peak, _, _, fly, number = left_out
            self._identified({"event": "identified", "id": number, "time": datetime.now().isoformat(timespec="seconds"),
                              "kind": kind, "signal": round(float(peak), 4), "camera_s": round(t, 2), "fly": fly,
                              "d1_busy": True, "latency_s": 0.0}, "d1 busy")

    # -- the camera ---------------------------------------------------------
    def _open(self):
        """The camera, or the --video file; None (reported) if it cannot be opened."""
        if self.args.video:
            try:
                return av.open(self.args.video)
            except (OSError, av.error.FFmpegError) as error:
                self._fail(f"cannot open the video '{self.args.video}': {error}")
                return None
        name = self.args.camera
        if name is None:
            found = list_cameras()
            if not found:
                self._fail("no camera found; name one with --camera (python facet.py --list-cameras)")
                return None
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
            return None
        return camera

    def _pictures(self, camera):
        """The frames; a video file starts when the fly is ready, plays at 30 a second and then ends the program."""
        if not self.args.video:
            yield from camera.decode(video=0)
            return
        while not self.fly_on and not self.stop.is_set():
            time.sleep(0.05)
        start, shown = time.perf_counter(), 0
        for frame in camera.decode(video=0):
            if frame.time * CAMERA_FPS + 1e-6 < shown:           # a faster video: some frames are left out
                continue
            while shown <= frame.time * CAMERA_FPS + 1e-6:       # a slower one: some are repeated
                time.sleep(max(0.0, start + shown / CAMERA_FPS - time.perf_counter()))
                shown += 1
                yield frame
        time.sleep(1.0)
        while self.thinking and not self.stop.is_set():
            time.sleep(0.1)
        self.close()

    def fps(self):
        """The frames a second that the camera really gives, over the last 60; 0 until there are a few."""
        times = list(self.arrivals)
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 10 and times[-1] > times[0] else 0.0

    def passage_limit(self):
        """The fly gets every picture at the same mean brightness, so in the dark the camera's noise grows with it and
        looks like motion. Under DARK the limit rises in proportion. Danger keeps its own: noise hardly reaches it, and
        a dimmer picture would hide real approaches."""
        return self.args.passage * max(1.0, DARK / max(self.brightness, 2.0))

    def _capture(self):
        recorder = Recorder(self.args.record) if self.args.record else None
        camera = self._open()
        if camera is None:
            return
        gray = []
        weights = np.array([0.299, 0.587, 0.114], np.float32)
        for frame in self._pictures(camera):
            if self.stop.is_set():
                break
            rgb = square(frame.to_ndarray(format="rgb24"))
            self.arrivals.append(time.perf_counter())
            if len(self.arrivals) == 60 and self.fps() < SLOW_FPS and not self.slow_told:
                self.slow_told = True
                log(f"the camera gives {self.fps():.0f} pictures a second instead of {CAMERA_FPS}: often there is too little "
                    "light. Motion looks faster than it is to the fly, and alarms are less reliable")
            if recorder:
                recorder.add(rgb)
            self.frames.append((self.captured, rgb))
            self.captured += 1
            gray.append((rgb @ weights).astype(np.uint8))
            self.brightness += (float(gray[-1].mean()) - self.brightness) / min(self.captured, 10)
            if len(gray) == CHUNK:
                # The fly keeps watching while d1 looks: it runs on the CPU, d1 on the GPU. When it is still busy,
                # this 100 ms is skipped, so it never falls behind the camera.
                if self.fly_on:
                    if self.to_fly.qsize():
                        self.skipped += 1
                    else:
                        self.sent.append(self.captured - CHUNK)
                        self.to_fly.put(np.stack(gray).tobytes())
                    self.offered += 1
                gray = []
        if recorder:
            recorder.close()
        camera.close()


# -- the terminal -----------------------------------------------------------
BLOCKS = " ▁▂▃▄▅▆▇█"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
BANNER_S = 3.0                         # how long the last alarm stays in the status bar


def fg(r, g, b):
    return f"\x1b[38;2;{r};{g};{b}m"


def bg(r, g, b):
    return f"\x1b[48;2;{r};{g};{b}m"


# One neutral scale and four colours, each with one meaning: red danger, blue passage, amber ON, teal OFF.
GROUND = (12, 14, 18)                  # every reset returns to it, whatever the terminal's theme
RESET, BOLD = "\x1b[0m" + bg(*GROUND) + fg(214, 218, 224), "\x1b[1m"
INK, SOFT, FAINT, LINE = fg(240, 242, 245), fg(150, 157, 168), fg(98, 105, 117), fg(52, 58, 69)
RED, BLUE, AMBER, TEAL, GREEN = fg(240, 98, 98), fg(104, 170, 245), fg(232, 184, 84), fg(84, 200, 190), fg(110, 196, 132)
BARS = {"danger": bg(158, 34, 40), "passage": bg(26, 66, 116), None: bg(24, 28, 36)}
KIND = {"danger": RED, "passage": BLUE}


def seen(text):
    """How many characters of `text` show."""
    return len(ANSI.sub("", text))


def clip(text, width):
    """`text` cut to `width` visible characters, its colours kept."""
    if seen(text) <= width:
        return text
    out, left, at = [], width - 1, 0
    for code in ANSI.finditer(text):
        part = text[at:code.start()]
        out += [part[:left], code.group()]
        left -= len(part[:left])
        at = code.end()
    return "".join(out) + text[at:][:left] + "…" + RESET


def row(left, width, right=""):
    """`left` and `right` at the two ends of `width` characters; the left one is cut if they do not fit."""
    left = clip(left, max(width - seen(right) - (1 if right else 0), 0))
    return left + " " * max(width - seen(left) - seen(right), 0) + right


def box(title, rows, width, height, right=""):
    """A titled frame, exactly `width` x `height` characters."""
    inner = width - 4
    top = f"{LINE}┌─ {RESET}{SOFT}{BOLD}{title}{RESET} "
    tail = f" {right}{RESET}{LINE} ─┐{RESET}" if right else f"{LINE}┐{RESET}"
    top += LINE + "─" * max(width - seen(top) - seen(tail), 0) + tail
    rows = (list(rows) + [""] * height)[:height - 2]
    return [top] + [f"{LINE}│{RESET} {row(r, inner)}{RESET} {LINE}│{RESET}" for r in rows] \
        + [f"{LINE}└{'─' * (width - 2)}┘{RESET}"]


def hue_rgb(hue, value):
    """HSV to RGB, hue in degrees, value 0-1; a little less than full saturation, easier on the eyes."""
    h = (hue % 360) / 60
    x = 1 - abs(h % 2 - 1)
    rgb = [(1, x, 0), (x, 1, 0), (0, 1, x), (0, x, 1), (x, 0, 1), (1, 0, x)][int(h) % 6]
    return tuple((0.18 + 0.82 * c) * value for c in rgb)


class Screen:
    """The eye as half-block characters, one pixel per column of the compound eye.

    Small: each column is one character wide and one half-block tall, 31 x 16 characters; rows of the hexagonal
    lattice that sit half a step apart share a pixel row. Large: two characters wide and two half-blocks tall,
    62 x 31, so neighbouring columns keep their half-step offset."""

    BASE = (30, 35, 45)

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
                base = 62 if g < 0.05 else 62 + 193 * g          # LPLC2 centres always faintly visible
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
                    glyph, code = " ", RESET
                elif bottom[0] < 0:
                    glyph, code = "▀", RESET + fg(*top)
                elif top[0] < 0:
                    glyph, code = "▄", RESET + fg(*bottom)
                else:
                    glyph, code = "▀", fg(*top) + bg(*bottom)
                if code != last:
                    parts.append(code)
                    last = code
                parts.append(glyph * self.cell)
            lines.append("".join(parts) + RESET)
        return lines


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


def middle(text, width):
    gap = max(width - seen(text), 0)
    return " " * (gap // 2) + text + " " * (gap - gap // 2)


def loading(f, width, height):
    """The mark and what is being loaded, until the fly sees."""
    mark = [INK + "".join("█" if a == b == "#" else "▀" if a == "#" else "▄" if b == "#" else " "
                          for a, b in zip(LOGO[i], LOGO[i + 1])) + RESET for i in range(0, len(LOGO), 2)]
    steps, now = ("loading d1", "starting the fly"), f.phase
    done = steps.index(now) if now in steps else 0
    names = ("d1-2B, the model that names things", "FlyVis, 45,669 neurons")
    dots = "." * (1 + int(time.time() * 2) % 3)
    lines = [f"{GREEN}✓{RESET} {SOFT}{n}{RESET}" if i < done else f"{INK}›{RESET} {INK}{n}{dots:3s}{RESET}" if i == done
             else f"{FAINT}· {n}{RESET}" for i, n in enumerate(names)]
    widest = max(seen(line) for line in lines)
    lines = mark + ["", f"{INK}{BOLD}facet{RESET}  {SOFT}a fly's eye, live{RESET}", ""] + [row(line, widest) for line in lines]
    lines = [clip(middle(line, width), width) for line in lines][:height]
    above = (height - len(lines)) // 2
    return [""] * above + lines + [""] * (height - len(lines) - above)


def level(v, threshold):
    """0-1 with the threshold half way up, whatever the size of the signal."""
    return max(v, 0.0) / (max(v, 0.0) + threshold)


def plot(levels, width, colour, limit=False):
    """The newest `width` levels (0-1) as columns two characters tall; with `limit`, the half over it in red."""
    levels = [0.0] * (width - len(levels)) + list(levels)[-width:]
    upper, lower = [], []
    for v in levels:
        eighths = int(round(np.clip(v, 0, 1) * 16))
        upper.append(BLOCKS[max(eighths - 8, 0)])
        lower.append(BLOCKS[max(min(eighths, 8), 1)])           # a line at the bottom even at rest
    return (RED if limit else colour) + "".join(upper) + RESET, colour + "".join(lower) + RESET


def signals(f, width, airy=False):
    """The three signals, two rows each (`airy`: with an empty one between them): motion and
    the Giant Fiber cross their limit half way up."""
    history = list(f.signals)
    now = history[-1] if history else (0.0, 0.0, 0.0)
    active = int((f.cells > LPLC2_ACTIVE).sum()) if f.cells is not None else 0
    a, limit = f.args, f.passage_limit()
    table = [
        ("Motion", "T4/T5", BLUE, [level(s[0], limit) for s in history], True, max(now[0], 0),
         "{:.3f}", limit, "passage"),
        ("Looming", "LPLC2", SOFT, [s[1] / LPLC2_FULL for s in history], False, active, "{} / 37", None, None),
        ("Escape", "Giant Fiber", AMBER, [level(s[2], a.threshold) for s in history], True, max(now[2], 0),
         "{:.2f}", a.threshold, "danger"),
    ]
    rows, wide = [], max(width - 13 - 14, 8)
    for name, cells, colour, levels, limited, value, form, limit, kind in table:
        upper, lower = plot(levels, wide, colour, limited)
        over = limit is not None and value >= limit
        off = kind and not f.use[kind]
        shown = f"{RED + BOLD if over else INK}{form.format(value)}{RESET}"
        note = FAINT + ("alarm off" if off else "cells" if limit is None else f"limit {limit:.2g}") + RESET
        rows += [""] * bool(airy and rows)
        rows += [f"{INK}{name:13s}{RESET}{upper}" + row("", 14 - seen(shown)) + shown,
                 f"{FAINT}{cells:13s}{RESET}{lower}" + row("", 14 - seen(note)) + note]
    return rows


ARROWS = "→↗↑↖←↙↓↘"


def arrow(angle):
    return ARROWS[int(round(angle / 45)) % 8]


def circuit(f):
    """T4 (ON) and T5 (OFF) by preferred direction, the whole-field flow and where LPLC2 is most active."""
    if f.subtypes is None or f.field is None:
        return [f"{FAINT}waiting for the fly{RESET}"]
    pref = f.layout["preferred"]

    def family(name, what, colour, idx):
        cells = []
        for i in sorted(idx, key=lambda i: round(pref[i] / 45) % 8):
            v = np.clip((f.subtypes[i] - SUBTYPE_NOISE) / (SUBTYPE_FULL - SUBTYPE_NOISE), 0, 1)
            cells.append(f"{SOFT}{arrow(pref[i])}{RESET} {colour if v > 0 else LINE}{BLOCKS[1 + int(v * 7)] * 2}{RESET}")
        return f"{INK}{name}{RESET} {FAINT}{what:4s}{RESET} " + "  ".join(cells)

    field = f.field
    tx, ty = field["translation"]
    size = float(np.hypot(tx, ty))
    move = f"{INK}{arrow(np.degrees(np.arctan2(ty, tx)))} {size:.2f}{RESET}" if size > 0.05 else f"{FAINT}still{RESET}"
    spot = field["lplc2_hotspot"]
    where = (f"{INK}{spot['azimuth_deg']:+.0f}° {spot['elevation_deg']:+.0f}°{RESET}" if spot else f"{FAINT}none{RESET}")
    return [family("T4", "ON", AMBER, range(4)), family("T5", "OFF", TEAL, range(4, 8)),
            f"{FAINT}Flow{RESET}    {move}", f"{FAINT}Looming{RESET} {where}"]


def alarms(f, width, height):
    """The log, newest first: when, what kind, how strong, what d1 says it is and how sure it is."""
    if not f.given:
        return [f"{FAINT}Nothing yet. Move a hand towards the camera.{RESET}"]
    named = {a["id"]: a for a in list(f.alarms)}
    wide = width >= 62
    bar = 10 if wide else 0
    rows = [FAINT + "Time      Alarm    " + ("Signal   " if wide else "") + "Object" + RESET]
    for g in list(f.given)[:height - 1]:
        a = named.get(g["id"])
        if a is None:
            what, right = f"{SOFT}identifying…{RESET}", ""
        elif "d1" in a:
            p = a["d1"]["p"]
            what = f"{INK}{BOLD}{a['d1']['label']}{RESET}"
            if "verdict" in a.get("fusion", {}):
                what += f" {FAINT}{a['fusion']['verdict']}{RESET}"
            full = int(round(p * bar))
            right = (f"{SOFT}{'━' * full}{LINE}{'━' * (bar - full)}{RESET} {INK}{p:4.0%}{RESET} "
                     f"{FAINT}{a['latency_s']:4.1f} s{RESET}")
        else:
            what, right = f"{FAINT}{'not named, d1 was busy' if 'd1_busy' in a else 'no answer'}{RESET}", ""
        signal = f"{SOFT}{(a or g)['signal']:<9.3f}{RESET}" if wide else ""
        when = f"{SOFT}{g['time'][11:19]}{RESET}  {KIND[g['kind']]}{g['kind'].capitalize():9s}{RESET}"
        rows.append(row(when + signal + what, width, right))
    return rows


def status(f, width):
    """The bar that says it all: nothing, a passage or a danger, and what it is as soon as d1 knows."""
    b = f.banner
    if b and b["what"] is not None and time.time() - b["since"] > BANNER_S:
        b = None
    kind = b and b["kind"]
    text = "Watching" if not b else ("▲  DANGER" if kind == "danger" else "●  PASSAGE")
    what = "" if not b else b["what"] or "identifying…"
    paint = BARS[kind] + (fg(255, 255, 255) if b else SOFT)
    left = f"  {BOLD}{text}\x1b[22m   {what}"
    return paint + row(left, width).replace(RESET, paint) + RESET


def compose(f, screens, columns, lines, large=None):
    """The whole window, `lines` rows of `columns` characters. `screens` caches the small and large eye. The parts
    that do not fit are left out: first the circuit, then the log; a narrow window stacks them."""
    if f.layout is None or f.flow is None:
        return loading(f, columns, lines)
    for size in (False, True):
        screens.setdefault(size, Screen(f.layout, size))
    body = lines - 5                                            # title, status bar, keys and two empty rows
    side_by_side = columns >= 84
    if large is None:
        large = side_by_side and columns >= 66 + 1 + 60 and body >= 35
    screen = screens[large]
    eye_width = max(screen.width * screen.cell + 4, 38)
    eye = [middle(r, eye_width - 4) for r in screen.eye(f.flow, f.cells)]
    legend = "  ".join(f"{fg(*(int(255 * c) for c in hue_rgb(h, 1.0)))}{a}{RESET} {FAINT}{n}{RESET}"
                       for a, n, h in (("→", "right", 0), ("↑", "up", 90), ("←", "left", 180), ("↓", "down", 270)))

    def eye_box(height):
        gap = [""] if height >= len(eye) + 4 else []
        return box("Eye", eye + gap + [middle(legend, eye_width - 4)], eye_width, height, f"{FAINT}721 columns")

    total = f"{RED}{f.count['danger']}{FAINT} danger  {BLUE}{f.count['passage']}{FAINT} passage"
    skipped = f.skipped / f.offered if f.offered else 0
    clock = int(time.time() - f.started)
    fps = f.fps()
    late = f"{AMBER if skipped > 0.05 else FAINT}skipped {skipped:.0%}{RESET}"
    if fps:
        slow, dark = fps < SLOW_FPS, f.brightness < DARK
        note = " too dark" if dark else " (more light?)" if slow and columns >= 100 else ""
        late = (f"{AMBER if slow or dark else FAINT}camera {fps:.0f} fps{note}{RESET}"
                + (f"   {late}" if columns >= 64 else ""))
    name = f" {INK}{BOLD}facet{RESET}" + (f"  {SOFT}a fly's eye, live{RESET}" if columns >= 50 else "") \
        + (f"  {FAINT}Pandora Lab{RESET}" if columns >= 64 else "")
    title = row(name, columns,
                f"{late}   {FAINT}{clock // 3600:02d}:{clock // 60 % 60:02d}:{clock % 60:02d}{RESET} ")
    key = lambda k, name, on=None: (f"{INK}{BOLD}{k}{RESET} {SOFT}{name}{RESET}"                                    # noqa: E731
                                    + ("" if on is None else f" {GREEN}on{RESET}" if on else f" {FAINT}off{RESET}"))
    keys = row(" " + "    ".join([key("D", "danger", f.use["danger"]), key("P", "passage", f.use["passage"]), key("Q", "quit")]),
               columns, f"{FAINT}d1 looks for {len(f.questions['what']['criteria'])} things{RESET} " if columns >= 70 else "")
    if side_by_side:
        width = columns - eye_width - 1
        lower = 6 if body >= len(eye) + 3 + 6 else 0
        left = eye_box(body - lower) + (box("Circuit", circuit(f), eye_width, lower) if lower else [])
        airy = body >= 22
        upper = 10 if airy else 8 if body >= 8 + 4 else body
        right = box("Signals", signals(f, width - 4, airy), width, upper)
        if body > upper:
            right += box("Alarms", alarms(f, width - 4, body - upper - 2), width, body - upper, total)
        rows = [a + " " + b for a, b in zip(left, right)]
    else:
        width, rows = columns, []
        if body >= len(eye) + 3:
            rows = [middle(r, columns) for r in eye_box(len(eye) + 3)]
        if body - len(rows) >= 8:
            rows += box("Signals", signals(f, width - 4), width, 8)
        if body - len(rows) >= 4:
            height = body - len(rows)
            rows += box("Alarms", alarms(f, width - 4, height - 2), width, height, total)
    rows = (rows + [""] * body)[:body]
    return [clip(r, columns) for r in ([title, status(f, columns), ""] + rows + ["", keys])[:lines]]


def terminal(f, large=None):
    import msvcrt

    os.system("")                         # turns on ANSI escape codes in the Windows console
    # Alternate screen, no cursor, no line wrapping (a narrow window cuts lines instead of breaking the eye).
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[?7l" + RESET + "\x1b[2J")
    screens, shown, last, size = {}, -1, 0.0, None
    try:
        while not f.stop.is_set():
            while msvcrt.kbhit():
                key = msvcrt.getwch().lower()
                if key == "q":
                    return
                if key in ("p", "d"):
                    name = "passage" if key == "p" else "danger"
                    f.use[name] = not f.use[name]
                    f.danger.rearm()
                    f.passage.rearm()
                    shown = -1
            columns, lines = os.get_terminal_size()
            if size != (columns, lines):  # the window was resized: clear what the old layout left
                size, shown = (columns, lines), -1
                sys.stdout.write(RESET + "\x1b[2J")
            if (f.version != shown or time.time() - last > 0.5) and time.time() - last > 0.08:
                shown, last = f.version, time.time()
                rows = compose(f, screens, columns, lines, large)
                sys.stdout.write("\x1b[H" + "\n".join(RESET + r + RESET + "\x1b[K" for r in rows) + "\x1b[J")
                sys.stdout.flush()
            time.sleep(0.03)
    finally:
        sys.stdout.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description="A fly's eye watching your webcam; d1 says what passed by.")
    ap.add_argument("--json", action="store_true", help="no screen: JSON lines on stdout, for each alarm the reflex and then what it was")
    ap.add_argument("--stream", action="store_true", help="with --json, also the signals every 100 ms")
    eye = ap.add_mutually_exclusive_group()
    eye.add_argument("--large", dest="large", action="store_const", const=True,
                     help="always the large eye, 62 x 31 characters (default: when the window has room)")
    eye.add_argument("--small", dest="large", action="store_const", const=False, help="always the small eye, 31 x 16")
    ap.add_argument("--no-passage", action="store_true", help="start with the passage alarm off")
    ap.add_argument("--no-danger", action="store_true", help="start with the danger alarm off")
    ap.add_argument("--threshold", type=float, default=0.8, help="Giant Fiber level for danger (default 0.8)")
    ap.add_argument("--passage", type=float, default=0.008, help="T4/T5 rise above rest for a passage (default 0.008)")
    ap.add_argument("--camera", default=None, help="DirectShow camera name (default: the first one found)")
    ap.add_argument("--video", metavar="FILE", help="watch a video file instead of the camera, at its real speed")
    ap.add_argument("--record", metavar="FILE", help=f"also save the first {RECORD_S} s seen by the fly, as an .mp4 video")
    ap.add_argument("--list-cameras", action="store_true", help="list the cameras found and exit")
    ap.add_argument("--labels", metavar="LIST",
                    help='what d1 may answer, comma separated: --labels "cat, dog, bird" (default: 15 desk objects)')
    ap.add_argument("--labels-file", metavar="FILE",
                    help="the answers from a text file, one per line, optionally 'name: what it means'")
    ap.add_argument("--question", default=QUESTION, help=f'what d1 is asked (default: "{QUESTION}")')
    ap.add_argument("--no-other", dest="other", action="store_false",
                    help="with your labels, do not add 'other' for anything that fits none of them")
    ap.add_argument("--fusion", action="store_true",
                    help="d1 looks twice: alone, then told what the fly felt; adds a verdict (slower)")
    ap.add_argument("--save", metavar="DIR", help="save each alarm's picture in DIR")
    ap.add_argument("--log", metavar="FILE", help="append the same JSON lines to FILE, in any mode")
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
