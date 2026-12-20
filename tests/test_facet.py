"""Tests for facet's pure functions: no camera, GPU, FlyVis or Pithos needed.

    pip install numpy pillow av pytest
    python -m pytest tests
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import facet  # noqa: E402


def labels_args(labels=None, labels_file=None, other=True):
    return SimpleNamespace(labels=labels, labels_file=labels_file, other=other)


# -- Trigger -------------------------------------------------------------------
def test_trigger_fires_at_peak_when_signal_falls():
    t = facet.Trigger(threshold=1.0)
    trace = [0.2, 0.5, 1.1, 1.5, 1.3, 0.4]
    events = [t.step(i * 0.02, v) for i, v in enumerate(trace)]
    fired = [e for e in events if e]
    assert fired == [(0.06, 1.5)]             # the peak, reported once


def test_trigger_below_threshold_never_fires():
    t = facet.Trigger(threshold=1.0)
    assert all(t.step(i, 0.99) is None for i in range(50))


def test_trigger_waits_settle_time_after_peak():
    t = facet.Trigger(threshold=1.0, settle=0.4)
    assert t.step(0.0, 2.0) is None           # arms
    assert t.step(0.1, 1.0) is None           # falling, but only 0.1 s after the peak
    assert t.step(0.3, 1.0) is None
    assert t.step(0.4, 1.0) == (0.0, 2.0)


def test_trigger_larger_peak_during_settle_replaces_it():
    t = facet.Trigger(threshold=1.0, settle=0.4)
    t.step(0.0, 2.0)
    t.step(0.2, 3.0)                          # a larger peak restarts the wait
    assert t.step(0.5, 1.0) is None
    assert t.step(0.7, 1.0) == (0.2, 3.0)


def test_trigger_fires_once_until_rearmed():
    t = facet.Trigger(threshold=1.0)
    t.step(0, 2.0)
    assert t.step(1, 0.0) == (0, 2.0)
    assert t.step(2, 5.0) is None and t.step(3, 0.0) is None
    t.rearm()
    t.step(4, 5.0)
    assert t.step(5, 0.0) == (4, 5.0)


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
def test_parse_cameras_new_ffmpeg():
    lines = ['"HD Webcam" (video)', '  Alternative name "@device_pnp_\\\\?\\usb#vid"',
             '"Microphone (Realtek)" (audio)', '"OBS Virtual Camera" (video)']
    assert facet.parse_cameras(lines) == ["HD Webcam", "OBS Virtual Camera"]


def test_parse_cameras_old_ffmpeg():
    lines = ["DirectShow video devices (some may be both video and audio devices)", ' "Logitech C920"',
             '    Alternative name "@device_pnp_..."', "DirectShow audio devices", ' "Microphone"']
    assert facet.parse_cameras(lines) == ["Logitech C920"]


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
