"""Tests for the trained reader, the tracker and d1's late answers."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[3] / "tests")]
import regions  # noqa: E402  (first: it adds the root to the path)
import fly  # noqa: E402
import fly_stream  # noqa: E402
import regions_train as training  # noqa: E402
from test_fly import network  # noqa: E402,F401

CONFIG = regions.Config()


def logits_at(track, x, y):
    at = fly.positions(fly.columns()) * 480 / fly.FIELD_DEG * (1, -1) + 240
    return np.where((np.abs(at - (x, y)) <= 32).all(1), 4.0, -4.0)


def test_the_reader_sees_what_it_was_trained_on():
    """The live reader and the training gather the same numbers in the same order."""
    rng, kind = np.random.default_rng(0), "fly"
    x, m = rng.normal(size=(12, 8, 722)).astype(np.float32), rng.normal(size=(12, 2)).astype(np.float32)
    x[:, :, 721] = 0
    reader = regions.Reader(kind)
    live = np.array([reader.read(a[:, :721], b * 5) for a, b in zip(x, m)])
    near, scaled = regions.neighbours(), x / reader.scale
    f, c = np.repeat(np.arange(12), 721), np.tile(np.arange(721), 12)
    z = training.points(scaled, m, near, f, c)
    a, b, c2, d = reader.layers
    assert np.allclose(live.ravel(), (np.maximum(z @ a + b, 0) @ c2 + d)[:, 0], atol=1e-3)


def test_the_object_stream_reads_more_and_changes_nothing(tmp_path, monkeypatch):
    """11 types of 721 neurons, the last 8 being T4/T5: the three before them are read too, in their order."""
    n = 11 * 721
    w = fly.sp.random(n, n, 0.0005, "csr", np.float32, 0)
    np.savez(tmp_path / "n.npz", data=w.data, indices=w.indices, indptr=w.indptr, bias=np.full(n, 0.1, np.float32),
             gain=np.full(n, 0.5, np.float32), state=np.zeros(n, np.float32), column=np.tile(np.arange(1, 722), 11),
             grid=np.arange(3 * 721, n).reshape(8, 721))
    monkeypatch.setattr(fly.Network.__init__, "__defaults__", (tmp_path / "n.npz",))
    frames = np.random.default_rng(0).integers(0, 255, (6, 480, 480), np.uint8)
    plain, wide = fly_stream.Stream(camera_fps=30), regions.ObjectStream(camera_fps=30)
    some, more = plain.look(frames), wide.look(frames)
    assert more.shape[1:] == (11, 721) and np.array_equal(some, more[:, :8]) and np.array_equal(plain.flow, wide.flow)
    assert np.array_equal(more[-1, 8:].ravel(), wide.network.voltage[:3 * 721])


def test_all_reads_the_neurons_and_then_the_light(monkeypatch):
    monkeypatch.setattr(regions, "Reader", lambda kind: None)
    monkeypatch.setattr(regions.PairAllRead, "fly_kind", None)
    monkeypatch.setattr(regions.PairAllRead, "neurons", lambda self, views: np.full((11, 721), 7.0))
    views = np.random.default_rng(0).integers(0, 255, (2, 480, 480), np.uint8)
    signal = regions.PairAllRead(CONFIG).signal(views)
    light = regions.PairEyeRead(CONFIG).signal(views)
    assert signal.shape == (12, 721) and (signal[:11] == 7).all() and np.array_equal(signal[11:], light)


def test_the_track_follows_an_object_and_ignores_a_flash():
    track = regions.Track(CONFIG)
    for i in range(20):
        track.update(logits_at(track, 150 + 5 * i, 240))
    x, y = track.best()
    assert abs(x - 245) <= 20 and abs(y - 240) <= 20
    track.update(np.maximum(logits_at(track, 100, 120), logits_at(track, 250, 240)))        # a second one, for a frame
    assert track.best()[0] > 200
    assert 0.99 < track.scores().sum() <= 1 + 1e-6              # near the border a little of the object is out of view


@pytest.mark.parametrize("size", [40, 96])
def test_the_track_finds_the_size(size):
    track = regions.Track(CONFIG)
    at = fly.positions(fly.columns()) * 480 / fly.FIELD_DEG * (1, -1) + 240
    for _ in range(10):
        track.update(np.where((np.abs(at - 250) <= size / 2).all(1), 4.0, -4.0))
    assert regions.SIZES[track.belief[-1].sum(1).argmax()] == size


def test_late_evidence_counts_as_if_it_had_come_in_time():
    late, early = regions.Track(CONFIG), regions.Track(CONFIG)
    rng = np.random.default_rng(0)
    extra = rng.normal(size=len(late.x)) * 0.1
    for i in range(50):
        seen = rng.normal(size=721)
        late.update(seen)
        early.update(seen)
        if i == 15:
            early.add(extra, 0)
        if i == 15 + regions.D1_DELAY:
            late.add(extra, regions.D1_DELAY)
    assert np.allclose(late.belief[-1], early.belief[-1])


def test_d1_is_asked_once_a_second_and_changes_nothing_before_it_answers(network, monkeypatch):      # noqa: F811
    monkeypatch.setattr(fly.Network.__init__, "__defaults__", (network,))
    asked = []
    frames = np.random.default_rng(0).integers(0, 255, (50, 480, 480), np.uint8)
    plain, helped = regions.PairRead(CONFIG), regions.PairD1(CONFIG, lambda picture: asked.append(picture.size) or 0.0)
    same = [np.array_equal(plain.update(f).scores, helped.update(f).scores, equal_nan=True) for f in frames]
    assert same[:regions.D1_FIRST + regions.D1_DELAY] == [True] * (regions.D1_FIRST + regions.D1_DELAY)
    assert not same[regions.D1_FIRST + regions.D1_DELAY]
    assert asked == [(320, 320)] * 2 and [a[0] for a in helped.answers] == [12, 42]
