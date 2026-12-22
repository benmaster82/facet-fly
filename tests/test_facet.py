"""Tests for facet's pure functions: no camera, GPU, FlyVis or Pithos needed.

    pip install numpy pillow av pytest
    python -m pytest tests
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import facet  # noqa: E402


def labels_args(labels=None, labels_file=None, other=True):
    return SimpleNamespace(labels=labels, labels_file=labels_file, other=other)


# -- Trigger -------------------------------------------------------------------
def test_trigger_reports_the_crossing_at_once_then_the_peak():
    t = facet.Trigger(threshold=1.0)
    trace = [0.2, 0.5, 1.1, 1.5, 1.3, 0.4]
    events = [t.step(i * 0.02, v) for i, v in enumerate(trace)]
    assert events == [None, None, ("on", 0.04, 1.1), None, ("peak", 0.06, 1.5), None]


def test_trigger_below_threshold_never_fires():
    t = facet.Trigger(threshold=1.0)
    assert all(t.step(i, 0.99) is None for i in range(50))


def test_trigger_waits_settle_time_after_peak():
    t = facet.Trigger(threshold=1.0, settle=0.4)
    assert t.step(0.0, 2.0) == ("on", 0.0, 2.0)
    assert t.step(0.1, 1.0) is None           # falling, but only 0.1 s after the peak
    assert t.step(0.2, 3.0) is None           # a larger peak restarts the wait
    assert t.step(0.5, 1.0) is None
    assert t.step(0.7, 1.0) == ("peak", 0.2, 3.0)


def test_trigger_rearms_by_itself():
    t = facet.Trigger(threshold=1.0, refractory=1.0, release=0.5)
    t.step(0.0, 2.0)
    assert t.step(0.1, 1.9)[0] == "peak"
    assert t.step(0.5, 0.1) is None and t.step(0.6, 2.0) is None      # too soon
    assert t.step(1.2, 2.0) is None                                   # late enough, but the signal never fell
    assert t.step(1.3, 0.4) is None                                   # re-armed here
    assert t.step(1.4, 1.2) == ("on", 1.4, 1.2)


def test_trigger_hold_drops_the_event():
    t = facet.Trigger(threshold=1.0, settle=0.4, refractory=1.0)
    t.step(0.0, 2.0)
    t.hold(0.1)
    assert t.step(0.6, 0.1) is None and t.step(1.0, 2.0) is None
    assert t.step(1.1, 2.0) == ("on", 1.1, 2.0)


# -- crop ----------------------------------------------------------------------
def frame(value=0):
    return np.full((facet.SIDE, facet.SIDE, 3), value, np.uint8)


def test_crop_without_change_returns_whole_frame():
    picture = facet.crop(frame(10), frame(10))
    assert picture.size == (facet.SIDE, facet.SIDE)


def test_crop_centres_on_what_changed():
    before, now = frame(), frame()
    now[300:340, 350:390] = 255               # a 40 px object
    picture = facet.crop(now, before)
    w, h = picture.size
    assert w == h == facet.MIN_CROP           # small objects get the minimum crop
    px = np.asarray(picture)
    assert px.max() == 255                    # the object is inside


def test_crop_stays_inside_the_frame():
    before, now = frame(), frame()
    now[-60:, -60:] = 255                     # in the bottom-right corner
    picture = facet.crop(now, before)
    assert np.asarray(picture).max() == 255
    assert picture.size[0] <= facet.SIDE


# -- square (camera frames of any resolution) ----------------------------------
@pytest.mark.parametrize("h, w", [(480, 640), (720, 1280), (1080, 1920), (480, 480), (600, 400)])
def test_square_gives_side_by_side(h, w):
    out = facet.square(np.zeros((h, w, 3), np.uint8))
    assert out.shape == (facet.SIDE, facet.SIDE, 3)
    assert out.dtype == np.uint8 and out.flags["C_CONTIGUOUS"]


def test_square_640x480_is_the_old_centre_crop():
    rgb = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)
    assert np.array_equal(facet.square(rgb), rgb[:, 80:560])


def test_square_keeps_the_centre():
    rgb = np.zeros((720, 1280, 3), np.uint8)
    rgb[:, 640:] = 255                        # right half white
    out = facet.square(rgb)
    assert out[:, :200].max() == 0 and out[:, -200:].min() == 255


# -- labels ----------------------------------------------------------------------
def test_default_labels():
    labels = facet.read_labels(labels_args())
    assert labels == facet.LABELS and labels is not facet.LABELS


def test_labels_from_list_add_other():
    labels = facet.read_labels(labels_args("cat, dog,  bird "))
    assert list(labels) == ["cat", "dog", "bird", "other"]
    assert labels["cat"] == "cat"


def test_labels_without_other():
    assert "other" not in facet.read_labels(labels_args("cat, dog", other=False))


def test_labels_file_with_meanings_and_comments(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text("# animals\ncat: A cat\n\ndog   # a comment\n", encoding="utf-8")
    labels = facet.read_labels(labels_args(labels_file=str(path)))
    assert labels == {"cat": "A cat", "dog": "dog", "other": "Something else"}


def test_example_labels_file_is_valid():
    labels = facet.read_labels(labels_args(labels_file=str(Path(facet.HERE) / "labels.example.txt")))
    assert len(labels) >= 2


def test_one_label_is_refused():
    with pytest.raises(SystemExit):
        facet.read_labels(labels_args("cat"))


# -- camera listing ----------------------------------------------------------------
WHOLE = ['"HD Webcam" (video)', '  Alternative name "@device_pnp_\\\\?\\usb#vid"',
         '"Microphone (Realtek)" (audio)', '"OBS Virtual Camera" (video)', '"Capture card" (audio, video)', '"Other" (none)']
PIECES = ['"HD Webcam"', ' (video', ')', '\n', '  Alternative name "@device_pnp_x"\n',
          '"Microphone (Realtek)"', ' (audio', ')', '\n', '  Alternative name "@device_cm_y"\n']


def test_parse_cameras_new_ffmpeg():
    for end in ("", "\n"):
        assert facet.parse_cameras(m + end for m in WHOLE) == ["HD Webcam", "OBS Virtual Camera", "Capture card"]


def test_parse_cameras_in_pieces():
    assert facet.parse_cameras(PIECES) == ["HD Webcam"]
    assert facet.parse_cameras(p.strip() for p in PIECES) == ["HD Webcam"]


def test_parse_cameras_old_ffmpeg():
    lines = ["DirectShow video devices (some may be both video and audio devices)", ' "Logitech C920"',
             '    Alternative name "@device_pnp_..."', "DirectShow audio devices", ' "Microphone"']
    for end in ("", "\n"):
        assert facet.parse_cameras(m + end for m in lines) == ["Logitech C920"]


def test_windows_names_the_cameras_when_ffmpeg_does_not(monkeypatch):
    monkeypatch.setattr(facet.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="HD Webcam\r\nCaméra\r\n".encode()))
    assert facet.windows_cameras() == ["HD Webcam", "Caméra"]


def test_parse_cameras_nothing():
    assert facet.parse_cameras(["dummy: I/O error"]) == []


# -- crash reports -------------------------------------------------------------------
def test_tail_of_a_log(tmp_path):
    path = tmp_path / "pithos.log"
    path.write_text("\n".join(f"line {i}" for i in range(30)), encoding="utf-8")
    text = facet.tail(path, lines=3)
    assert "line 29" in text and "line 27" in text and "line 26" not in text and str(path) in text


def test_tail_of_a_missing_or_empty_log(tmp_path):
    assert facet.tail(tmp_path / "missing.log") == ""
    (tmp_path / "empty.log").write_text("", encoding="utf-8")
    assert facet.tail(tmp_path / "empty.log") == ""


# -- alarms: the fly's state at the peak -------------------------------------------------
def make_facet(**options):
    defaults = dict(question="What?", labels="hand, ball", labels_file=None, other=True, no_passage=False,
                    no_danger=False, threshold=0.8, passage=0.008, json=False, stream=False, log=None, save=None,
                    fusion=False, port=0, video=None, record=None)
    f = facet.Facet(SimpleNamespace(**{**defaults, **options}))
    f._fail = lambda message: None
    return f


def replay(f, peak, kind):
    """Feed `f` the fly's lines for 40 chunks with an alarm in chunk `peak`; T4a carries the chunk's number."""
    layout = {"xy": [[0, 0], [10, 0]], "lplc2": [0, 1], "subtypes": ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"]}
    lines = ["layout " + json.dumps(layout), "ready"]
    for c in range(40):
        f.sent.append(3 * c)
        f.frames.append((3 * c, frame()))
        gf, motion = [0.0] * 5, [0.01] * 5
        if c == peak and kind == "danger":
            gf = [0.3, 0.9, 1.6, 0.6, 0.2]
        if c == peak and kind == "passage":
            motion = [0.02, 0.03, 0.04, 0.03, 0.02]
        lines += [" ".join(map(str, gf)), "motion " + " ".join(map(str, motion)), "flow 0 0 0 0",
                  f"subtypes {c} 0 0 0 0 0 0 0", "lplc2 0 0"]
    f._read(SimpleNamespace(stdout=[(line + "\n").encode() for line in lines], wait=lambda: 0))


@pytest.mark.parametrize("kind", ["danger", "passage"])
def test_alarm_carries_the_state_of_its_peak(kind):
    f = make_facet()
    replay(f, 20, kind)
    job = f.jobs.get_nowait()
    assert job[0] == kind and job[1] == pytest.approx(2.04)
    assert job[5]["t4t5"]["T4a"] == 20


def feed(f, traces):
    """Feed `f` one chunk per item, a list of Giant Fiber values, with some motion; the lines it reports."""
    reports = []
    f._report = reports.append
    layout = {"xy": [[0, 0], [10, 0]], "lplc2": [0, 1], "subtypes": [f"T{i}" for i in range(8)]}
    lines = ["layout " + json.dumps(layout), "ready"]
    for c, gf in enumerate(traces):
        f.sent.append(3 * c)
        f.frames.append((3 * c, frame()))
        lines += [" ".join(map(str, gf)), "motion 0 0 0 0 0", "flow 0 0 0 0", "subtypes 0 0 0 0 0 0 0 0", "lplc2 0 0"]
    f._read(SimpleNamespace(stdout=[(line + "\n").encode() for line in lines], wait=lambda: 0))
    return reports


QUIET, RISING, FALLING = [0.0] * 5, [0.2, 0.5, 0.9, 1.2, 1.4], [1.5, 1.3, 0.8, 0.3, 0.1]


def test_reflex_comes_at_the_crossing_not_at_the_peak():
    f = make_facet()
    reports = feed(f, [QUIET, RISING])                   # the signal is still rising: d1 has nothing to look at yet
    assert [r["event"] for r in reports] == ["reflex"] and reports[0]["signal"] == 0.9
    assert reports[0]["camera_s"] == pytest.approx(0.14) and f.jobs.empty()
    assert f.banner["kind"] == "danger" and f.banner["what"] is None


def test_a_second_danger_is_reported_while_d1_is_busy():
    f = make_facet()                                     # nobody takes the jobs: d1 never answers
    reports = feed(f, [QUIET, RISING, FALLING] + [QUIET] * 10 + [RISING, FALLING])
    assert [(r["event"], r["id"]) for r in reports] == [("reflex", 1), ("reflex", 2), ("identified", 1)]
    assert reports[2]["d1_busy"] and "d1" not in reports[2]     # its picture made room for the newer one
    assert f.jobs.get_nowait()[-1] == 2


def test_a_waiting_danger_is_not_traded_for_a_passage():
    f = make_facet()
    feed(f, [QUIET])
    f._look("danger", 0.0, 1.5, 1)
    f._look("passage", 0.0, 0.02, 2)
    assert f.jobs.get_nowait()[-1] == 1


def test_an_approach_is_not_also_a_passage():
    f = make_facet()
    f.rest.extend([0.0] * 100)
    reports = []
    f._report = reports.append
    f.chunk = {"start": 0, "passage": 0.0, "gf": 0.0}
    for i in range(300):                                 # motion first, then the Giant Fiber, then quiet
        t = i / facet.FLY_FPS
        f._giant_fiber(t, 1.5 - abs(t - 0.5) * 5 if 0.2 < t < 0.8 else 0.0)
        f._motion(t, 0.03 if t < 0.7 else 0.0)
    assert {alarm[1] for alarm in f.pending} == {"danger"}


# -- fusion --------------------------------------------------------------------------------
def test_describe_danger():
    text = facet.describe({"on_share": 0.2, "lplc2_hotspot": {"azimuth_deg": 19.2, "elevation_deg": -32.2}}, "danger")
    assert "something dark is approaching the camera fast, in the lower right part" in text
    text = facet.describe({"on_share": 0.5, "lplc2_hotspot": {"azimuth_deg": 3, "elevation_deg": -4}}, "danger")
    assert "something is approaching" in text and "in the centre part" in text


@pytest.mark.parametrize("flow, words", [([-0.4, 0.1], ", towards the left."), ([0.3, 0.3], ", moving up and right."),
                                         ([0.0, -0.4], ", moving down."), ([0.01, 0.0], "across the view.")])
def test_describe_passage(flow, words):
    text = facet.describe({"translation": flow, "on_share": 0.1}, "passage")
    assert words in text and "dark" not in text


def test_describe_without_signals():
    assert "approaching" in facet.describe({}, "danger") and "moved" in facet.describe({}, "passage")


def test_verdict():
    assert facet.verdict("hand", "hand", 0.9) == "confirmed"
    assert facet.verdict("hand", "ball", 0.9) == "uncertain"
    assert facet.verdict("hand", "hand", 0.5) == "uncertain"
    assert facet.verdict("hand", "hand", 0.1) == "rejected"


@pytest.fixture
def d1():
    """A stand-in for Pithos: records the requests; 'real' is answered only while `d1.real` is set."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append(body)
            answers = {"what": {"choice": "hand", "confidence": 0.8, "probabilities": {"hand": 0.8, "ball": 0.2}}}
            if server.real is not None:
                answers["real"] = {"noul": server.real}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"answers": answers}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.real = [], 0.9
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def answer(f, close_up=True):
    whole = Image.fromarray(frame())
    f._answer("danger", 1.0, 1.5, whole.crop((0, 0, 200, 200)) if close_up else whole, whole, {"on_share": 0.2})
    return f.alarms[0]


def test_without_fusion_one_request_and_no_state(d1):
    event = answer(make_facet(port=d1.server_port))
    assert len(d1.requests) == 1 and set(d1.requests[0]) == {"images", "questions"}
    assert event["d1"]["label"] == "hand" and "fusion" not in event


def test_fusion_asks_blind_first_then_with_the_state(d1):
    event = answer(make_facet(port=d1.server_port, fusion=True))
    blind, fused = d1.requests
    assert "state" not in blind and len(blind["images"]) == 1 and set(blind["questions"]) == {"what"}
    assert "approaching" in fused["state"] and len(fused["images"]) == 2 and set(fused["questions"]) == {"what", "real"}
    assert event["fusion"]["verdict"] == "confirmed" and event["fusion"]["real"] == 0.9


def test_fusion_sends_the_whole_view_once(d1):
    answer(make_facet(port=d1.server_port, fusion=True), close_up=False)
    assert len(d1.requests[1]["images"]) == 1 and "second" not in d1.requests[1]["state"]


def test_fusion_failure_keeps_the_first_answer(d1):
    d1.real = None
    f = make_facet(port=d1.server_port, fusion=True)
    event = answer(f)
    assert event["d1"]["label"] == "hand" and event["fusion"]["verdict"] == "unavailable"


# -- the screen ------------------------------------------------------------------------
def test_clip_and_row_count_only_what_shows():
    text = facet.RED + "danger" + facet.RESET + " ahead"
    assert facet.seen(text) == 12 and facet.seen(facet.clip(text, 8)) == 8
    assert facet.ANSI.sub("", facet.clip(text, 8)) == "danger …"
    assert facet.ANSI.sub("", facet.row(text, 20, "1 s")) == "danger ahead     1 s"


def test_the_limit_is_half_way_up():
    assert facet.level(0.8, 0.8) == 0.5 and facet.level(-1, 0.8) == 0 and 0.9 < facet.level(80, 0.8) < 1
    upper, lower = (facet.ANSI.sub("", r) for r in facet.plot([0.0, 0.5, 1.0], 3, facet.BLUE, True))
    assert upper == "  █" and lower == "▁██"


@pytest.mark.parametrize("columns, lines", [(120, 30), (160, 46), (100, 24), (84, 20), (70, 40), (50, 14), (20, 6)])
def test_the_screen_fits_any_window(columns, lines):
    fly = pytest.importorskip("fly")
    f = make_facet()
    assert len(facet.compose(f, {}, columns, lines)) == lines            # loading
    xy = fly.positions(fly.columns())
    f.layout = {"xy": xy.tolist(), "lplc2": list(range(0, 370, 10)), "preferred": [0, 90, 180, 270] * 2}
    f.flow, f.cells, f.subtypes = np.ones((721, 2), np.float32), np.full(37, 0.02, np.float32), np.full(8, 0.3, np.float32)
    f.field = {"translation": [0.4, 0.1], "lplc2_hotspot": {"azimuth_deg": 19.2, "elevation_deg": -32.2}}
    f.signals.extend([(0.2, 0.03, 1.2)] * 200)
    for number in range(30):
        event = {"id": number, "time": "2026-12-22T16:51:03.100", "kind": "danger", "signal": 1.2}
        f.given.appendleft(event)
        if number % 3:
            f.alarms.appendleft({**event, "latency_s": 0.9, **({"d1": {"label": "a very long label " * 3, "p": 0.9}} if number % 2 else {"d1_busy": True})})
    f.banner = {"id": 29, "kind": "danger", "since": 0, "what": None}
    rows = facet.compose(f, {}, columns, lines)
    assert len(rows) == lines and max(facet.seen(r) for r in rows) <= columns
    assert "DANGER" in facet.ANSI.sub("", rows[1])


# -- the camera's real rate ---------------------------------------------------------------
def test_fps_is_measured():
    f = make_facet()
    assert f.fps() == 0
    f.arrivals.extend(i / 10 for i in range(30))
    assert f.fps() == pytest.approx(10)


def test_a_recording_keeps_the_real_times(tmp_path, monkeypatch):
    now = [5.0]
    monkeypatch.setattr(facet.time, "perf_counter", lambda: now[0])
    path = tmp_path / "clip.mp4"
    recorder = facet.Recorder(str(path))
    for _ in range(facet.RECORD_S * 10 + 20):            # 10 a second, longer than what is kept
        recorder.add(frame())
        now[0] += 0.1
    times = [f.time for f in facet.av.open(str(path)).decode(video=0)]
    assert len(times) == pytest.approx(facet.RECORD_S * 10, abs=2) and times[11] - times[1] == pytest.approx(1.0, abs=0.01)


def test_in_the_dark_only_the_passage_limit_rises():
    f = make_facet()
    assert f.passage_limit() == f.args.passage
    f.brightness = 8.0
    assert f.passage_limit() == pytest.approx(4 * f.args.passage)
    f.passage.rearm()
    f.rest.extend([0.0] * 100)
    for i in range(100):
        f.chunk = {"start": 0, "passage": 0.0, "gf": 0.0}
        f._motion(i / facet.FLY_FPS, 0.03 if i < 10 else 0.0)
    assert not f.pending and f.danger.threshold == f.args.threshold
